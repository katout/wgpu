/*!
Test that the SPIR-V backend emits explicit layout decorations only on types
that can be laid out in host-shareable memory.

Vulkan forbids `Offset`, `ArrayStride` and `MatrixStride` on types used by
`Workgroup` variables, and on `Function`/`Private` variables from SPIR-V 1.5
on (`VUID-StandaloneSpirv-None-10684`).
*/

#![cfg(all(feature = "wgsl-in", spv_out))]

use rspirv::dr::{Module, Operand};
use spirv::{Decoration, Op, StorageClass};

fn compile(source: &str) -> Module {
    use naga::back::spv;
    use naga::valid;

    let module = naga::front::wgsl::parse_str(source).unwrap();
    let info = valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::all())
        .validate(&module)
        .expect("validation failed");
    let options = spv::Options {
        lang_version: (1, 6),
        ..Default::default()
    };
    let mut words = vec![];
    spv::Writer::new(&options)
        .unwrap()
        .write(&module, &info, None, &None, &mut words)
        .unwrap();
    rspirv::dr::load_words(words).unwrap()
}

/// Does `type_id`, or any type it contains, carry a layout decoration?
fn has_layout(module: &Module, type_id: u32) -> bool {
    let layout_decorated = module.annotations.iter().any(|inst| {
        let (target, decoration) = match inst.class.opcode {
            Op::Decorate => (&inst.operands[0], &inst.operands[1]),
            Op::MemberDecorate => (&inst.operands[0], &inst.operands[2]),
            _ => return false,
        };
        *target == Operand::IdRef(type_id)
            && matches!(
                *decoration,
                Operand::Decoration(
                    Decoration::Offset | Decoration::ArrayStride | Decoration::MatrixStride
                )
            )
    });
    if layout_decorated {
        return true;
    }
    let Some(ty) = module
        .types_global_values
        .iter()
        .find(|inst| inst.result_id == Some(type_id))
    else {
        return false;
    };
    match ty.class.opcode {
        Op::TypeArray | Op::TypeRuntimeArray => has_layout(module, ty.operands[0].unwrap_id_ref()),
        Op::TypeStruct => ty
            .operands
            .iter()
            .any(|member| has_layout(module, member.unwrap_id_ref())),
        _ => false,
    }
}

/// Layout status of the pointee type of every variable in `class`.
fn variable_layouts(module: &Module, class: StorageClass) -> Vec<bool> {
    let globals = module.types_global_values.iter();
    let locals = module
        .functions
        .iter()
        .flat_map(|function| function.blocks.iter())
        .flat_map(|block| block.instructions.iter());
    globals
        .chain(locals)
        .filter(|inst| {
            inst.class.opcode == Op::Variable && inst.operands[0] == Operand::StorageClass(class)
        })
        .map(|var| {
            let pointer_id = var.result_type.unwrap();
            let pointer = module
                .types_global_values
                .iter()
                .find(|inst| inst.result_id == Some(pointer_id))
                .unwrap();
            has_layout(module, pointer.operands[1].unwrap_id_ref())
        })
        .collect()
}

#[test]
fn local_and_workgroup_types_have_no_layout() {
    let module = compile(
        "
        struct Pair { a: u32, b: vec2<f32>, m: mat2x2<f32> }
        struct Data { values: array<u32, 4> }
        @group(0) @binding(0) var<storage, read_write> data: Data;
        var<workgroup> shared_values: array<f32, 64>;
        var<private> private_pair: Pair;

        @compute @workgroup_size(64)
        fn main(@builtin(local_invocation_index) i: u32) {
            var pair = Pair(i, vec2(1.0), mat2x2<f32>());
            var table = array(vec2(1.0), vec2(2.0), vec2(3.0));
            shared_values[i] = table[i % 3u].x + pair.b.y;
            private_pair = pair;
            data.values[i % 4u] = u32(shared_values[63u - i]) + private_pair.a;
        }
        ",
    );
    assert_eq!(
        variable_layouts(&module, StorageClass::StorageBuffer),
        [true]
    );
    assert_eq!(variable_layouts(&module, StorageClass::Workgroup), [false]);
    assert_eq!(variable_layouts(&module, StorageClass::Private), [false]);
    assert_eq!(
        variable_layouts(&module, StorageClass::Function),
        [false, false]
    );
}

#[test]
fn type_shared_with_buffer_keeps_layout() {
    // A `Function` variable of a buffer type must name the same SPIR-V type as
    // the buffer, so it keeps the decorations.
    let module = compile(
        "
        struct Pair { a: u32, b: u32 }
        @group(0) @binding(0) var<storage, read_write> data: Pair;

        @compute @workgroup_size(1)
        fn main() {
            var copy = data;
            copy.a += 1u;
            data = copy;
        }
        ",
    );
    assert_eq!(
        variable_layouts(&module, StorageClass::StorageBuffer),
        [true]
    );
    assert_eq!(variable_layouts(&module, StorageClass::Function), [true]);
}
