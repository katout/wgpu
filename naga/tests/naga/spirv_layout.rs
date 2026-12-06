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

fn find_type(module: &Module, type_id: u32) -> &rspirv::dr::Instruction {
    module
        .types_global_values
        .iter()
        .find(|inst| inst.result_id == Some(type_id))
        .unwrap()
}

/// Does `target` (or member `member` of it) carry `decoration`?
fn decorated(module: &Module, target: u32, member: Option<u32>, decoration: Decoration) -> bool {
    module
        .annotations
        .iter()
        .any(|inst| match (inst.class.opcode, member) {
            (Op::Decorate, None) => {
                inst.operands[0] == Operand::IdRef(target)
                    && inst.operands[1] == Operand::Decoration(decoration)
            }
            (Op::MemberDecorate, Some(index)) => {
                inst.operands[0] == Operand::IdRef(target)
                    && inst.operands[1] == Operand::LiteralBit32(index)
                    && inst.operands[2] == Operand::Decoration(decoration)
            }
            _ => false,
        })
}

/// Is `type_id` completely laid out: every array (at any depth) has `ArrayStride`,
/// every struct member has `Offset`, and every matrix member has `MatrixStride`?
fn fully_laid_out(module: &Module, type_id: u32) -> bool {
    let ty = find_type(module, type_id);
    match ty.class.opcode {
        Op::TypeArray | Op::TypeRuntimeArray => {
            decorated(module, type_id, None, Decoration::ArrayStride)
                && fully_laid_out(module, ty.operands[0].unwrap_id_ref())
        }
        Op::TypeStruct => ty.operands.iter().enumerate().all(|(index, member)| {
            let index = index as u32;
            let member_id = member.unwrap_id_ref();
            let mut element = find_type(module, member_id);
            while matches!(element.class.opcode, Op::TypeArray | Op::TypeRuntimeArray) {
                element = find_type(module, element.operands[0].unwrap_id_ref());
            }
            decorated(module, type_id, Some(index), Decoration::Offset)
                && (element.class.opcode != Op::TypeMatrix
                    || decorated(module, type_id, Some(index), Decoration::MatrixStride))
                && fully_laid_out(module, member_id)
        }),
        _ => true,
    }
}

/// Is the pointee type of every variable in `class` fully laid out?
fn buffer_layouts(module: &Module, class: StorageClass) -> Vec<bool> {
    variables(module, class)
        .map(|pointee| fully_laid_out(module, pointee))
        .collect()
}

/// Pointee types of every variable in `class`.
fn variables(module: &Module, class: StorageClass) -> impl Iterator<Item = u32> + '_ {
    let globals = module.types_global_values.iter();
    let locals = module
        .functions
        .iter()
        .flat_map(|function| function.blocks.iter())
        .flat_map(|block| block.instructions.iter());
    globals
        .chain(locals)
        .filter(move |inst| {
            inst.class.opcode == Op::Variable && inst.operands[0] == Operand::StorageClass(class)
        })
        .map(|var| find_type(module, var.result_type.unwrap()).operands[1].unwrap_id_ref())
}

/// Does the pointee type of every variable in `class` carry any layout decoration?
fn variable_layouts(module: &Module, class: StorageClass) -> Vec<bool> {
    variables(module, class)
        .map(|pointee| has_layout(module, pointee))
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
    assert_eq!(buffer_layouts(&module, StorageClass::StorageBuffer), [true]);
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
    assert_eq!(buffer_layouts(&module, StorageClass::StorageBuffer), [true]);
    assert_eq!(variable_layouts(&module, StorageClass::Function), [true]);
}

#[test]
fn uniform_and_immediate_types_are_fully_laid_out() {
    // The same struct shape used by a `Function` variable must stay undecorated
    // while the `Uniform` and `PushConstant` copies keep every decoration.
    let module = compile(
        "
        struct Inner { m: mat3x3<f32>, v: array<vec4<f32>, 2> }
        struct Params { inner: Inner, list: array<Inner, 2>, scale: f32 }
        struct Tint { color: vec4<f32>, m: mat2x2<f32> }
        struct Small { m: mat2x2<f32>, tint: Tint }
        @group(0) @binding(0) var<uniform> params: Params;
        var<immediate> small: Small;
        @group(0) @binding(1) var<storage, read_write> out: array<f32>;

        @compute @workgroup_size(1)
        fn main() {
            var local = array(vec4(1.0), vec4(2.0), vec4(3.0));
            let k = u32(params.scale) % 2u;
            out[0] = params.list[k].v[k].x + small.tint.color.x + local[k + 1u].y
                + params.inner.m[0].x + small.m[1].y + small.tint.m[0].x;
        }
        ",
    );
    assert_eq!(buffer_layouts(&module, StorageClass::Uniform), [true]);
    assert_eq!(buffer_layouts(&module, StorageClass::PushConstant), [true]);
    assert_eq!(buffer_layouts(&module, StorageClass::StorageBuffer), [true]);
    assert_eq!(variable_layouts(&module, StorageClass::Function), [false]);
}
