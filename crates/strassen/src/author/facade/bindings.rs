use crate::author::llm::Tokens;
use crate::author::net::{AuthorError, AuthorResult, Value};
use crate::author::ops::{Seq, SeqLayout};
use crate::author::sampler::{Branches, Guidance, Guided, Interval, Preds, Step, StepInfo};

use super::Tensor;

// ============================================================================
// Sealed Bindings<'r>, StateBindings<'r>, Conditioning<'r> (`API-REVISION` A1, A2, A5, A6)
// ============================================================================

/// Macro-support plumbing for `#[derive(Bindings)]` — not part of the stable public API.
#[doc(hidden)]
pub mod __bindings_private {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::rc::Rc;

    use crate::author::net::{InputRecorder, Value};
    use crate::author::sampler::{Preds, ResolvedDynamicInput};
    use crate::exec::graph::ValId;

    pub trait Sealed {}

    /// Recursive container shape token used by [`crate::author::facade::Request::advance`] to reject variant or
    /// length rearrangements (e.g. `(Some(a), None) -> (None, Some(b))`) BEFORE execution
    /// (`AUDIT.md` P0-3).
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum BindingShape {
        Leaf,
        Unit,
        Option(Option<Box<BindingShape>>),
        Vec(Vec<BindingShape>),
        Tuple(Vec<BindingShape>),
        Guided(Box<BindingShape>, Box<BindingShape>),
    }

    /// Type-level ownership tag so `StateBindings<'r>` is implemented by one blanket impl for
    /// owned bindings only (with zero trivial-bound errors on `#[derive(Bindings)]` structs!).
    pub trait OwnershipKind {
        type And<Rhs: OwnershipKind>: OwnershipKind;
    }

    pub struct Owned;
    pub struct NotOwned;

    impl OwnershipKind for Owned {
        type And<Rhs: OwnershipKind> = Rhs;
    }

    impl OwnershipKind for NotOwned {
        type And<Rhs: OwnershipKind> = NotOwned;
    }

    /// Type-level conditioning dispatch tag separating plain bindings (`Pred = Value`) from
    /// [`crate::author::sampler::Guided`] (`Pred = Preds`) with zero coherence overlap.
    pub trait ConditioningKind: 'static {
        type Pred<'g>;
        fn into_preds<'g>(pred: Self::Pred<'g>) -> Preds<'g>
        where
            Self: 'g;
    }

    pub struct PlainKind;
    pub struct GuidedKind;

    impl ConditioningKind for PlainKind {
        type Pred<'g> = Value<'g>;
        #[inline]
        fn into_preds<'g>(pred: Value<'g>) -> Preds<'g>
        where
            Self: 'g,
        {
            Preds::cond_only(pred)
        }
    }

    impl ConditioningKind for GuidedKind {
        type Pred<'g> = Preds<'g>;
        #[inline]
        fn into_preds<'g>(pred: Preds<'g>) -> Preds<'g>
        where
            Self: 'g,
        {
            pred
        }
    }

    /// One flattened input slot collected from a [`super::Bindings`] container.
    pub enum BoundInput<'r> {
        Tensor(super::Tensor<'r>),
        ScalarF32(f32),
        ScalarI64(i64),
        TokensI32(Vec<i32>),
    }

    /// Cursor over recording-local input [`Value<'g>`]s during [`super::Bindings::bind_values`].
    pub struct BindContext<'g> {
        pub(crate) values: Vec<Value<'g>>,
        pub(crate) cursor: usize,
        pub(crate) recorder: Option<InputRecorder<'g>>,
        pub(crate) dynamic_sink: Option<Rc<RefCell<BTreeMap<ValId, ResolvedDynamicInput>>>>,
        pub(crate) next_step_ordinal: usize,
    }

    impl<'g> BindContext<'g> {
        #[inline]
        pub(crate) fn new(
            values: &[Value<'g>],
            recorder: Option<InputRecorder<'g>>,
            dynamic_sink: Option<Rc<RefCell<BTreeMap<ValId, ResolvedDynamicInput>>>>,
        ) -> Self {
            Self {
                values: values.to_vec(),
                cursor: 0,
                recorder,
                dynamic_sink,
                next_step_ordinal: 0,
            }
        }

        #[inline]
        pub fn next_value(&mut self) -> Value<'g> {
            let v = self.values[self.cursor];
            self.cursor += 1;
            v
        }

        #[inline]
        pub(crate) fn recorder(&self) -> Option<InputRecorder<'g>> {
            self.recorder
        }

        #[inline]
        pub(crate) fn dynamic_sink(
            &self,
        ) -> Option<Rc<RefCell<BTreeMap<ValId, ResolvedDynamicInput>>>> {
            self.dynamic_sink.as_ref().map(Rc::clone)
        }

        #[inline]
        pub(crate) fn next_step_ordinal(&mut self) -> usize {
            let n = self.next_step_ordinal;
            self.next_step_ordinal += 1;
            n
        }
    }
}

use __bindings_private::{
    BindContext, BindingShape, BoundInput, ConditioningKind, GuidedKind, NotOwned, Owned,
    OwnershipKind, PlainKind, Sealed,
};

/// Sealed mapping from request-scoped inputs (`Tensor<'r>`, `f32`, `i64`, `StepInfo`, `Guided<T>`,
/// tuples up to arity 8, `Option`, `Vec`, and `#[derive(Bindings)]` records) to recording-local
/// values (`API-REVISION` A1 & A6).
pub trait Bindings<'r>: Sealed {
    type Values<'g>;
    #[doc(hidden)]
    type Ownership: OwnershipKind;
    #[doc(hidden)]
    type Conditioning: ConditioningKind;

    #[doc(hidden)]
    fn is_owned_binding() -> bool {
        true
    }
    #[doc(hidden)]
    fn __guidance_spec(&self) -> Option<(Guidance, Interval)> {
        None
    }
    #[doc(hidden)]
    fn binding_shape(&self) -> BindingShape;
    #[doc(hidden)]
    fn values_shape<'g>(values: &Self::Values<'g>) -> BindingShape;
    #[doc(hidden)]
    fn __type_contains_guided() -> bool {
        false
    }
    #[doc(hidden)]
    fn contains_guided(&self) -> bool {
        Self::__type_contains_guided()
    }
    #[doc(hidden)]
    fn contains_nested_guided(&self) -> bool {
        self.contains_guided()
    }
    #[doc(hidden)]
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>);
    #[doc(hidden)]
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Self::Values<'g>;
    #[doc(hidden)]
    fn collect_values<'g>(values: Self::Values<'g>, out: &mut Vec<Value<'g>>);
    #[doc(hidden)]
    fn rebuild_from_tensors(
        &self,
        tensors: &[Tensor<'r>],
        cursor: &mut usize,
    ) -> AuthorResult<Self>
    where
        Self: Sized;
}

/// Sealed marker trait for owned mutable [`State<'r, S>`] containers (`API-REVISION` A5).
///
/// Implemented ONLY for owned [`Tensor<'r>`], `Option<S>`, `Vec<S>`, tuples up to arity 8 of
/// `StateBindings<'r>`, and `#[derive(Bindings)]` structs whose fields are all owned — NEVER `&T`,
/// `f32`, `i64`, `StepInfo`, or `Guided<T>`.
pub trait StateBindings<'r>: Bindings<'r> {}

impl<'r, T> StateBindings<'r> for T where T: Bindings<'r, Ownership = Owned> {}

/// Sealed conditioning trait for [`Request::sample`] (`API-REVISION` A2).
///
/// - Plain bindings yield `Pred<'g> = Value<'g>`.
/// - [`Guided<T>`] yields `Values<'g> = Branches<T::Values<'g>>` and `Pred<'g> = Preds<'g>`.
pub trait Conditioning<'r>: Bindings<'r> {
    type Pred<'g>;

    #[doc(hidden)]
    fn into_preds<'g>(pred: Self::Pred<'g>) -> Preds<'g>;
}

impl<'r, T> Conditioning<'r> for T
where
    T: Bindings<'r> + ?Sized,
{
    type Pred<'g> = <T::Conditioning as ConditioningKind>::Pred<'g>;

    #[inline]
    fn into_preds<'g>(pred: Self::Pred<'g>) -> Preds<'g> {
        <T::Conditioning as ConditioningKind>::into_preds(pred)
    }
}

impl Sealed for () {}
impl<'r> Bindings<'r> for () {
    type Values<'g> = ();
    type Ownership = NotOwned;
    type Conditioning = PlainKind;
    fn is_owned_binding() -> bool {
        false
    }
    fn binding_shape(&self) -> BindingShape {
        BindingShape::Unit
    }
    fn values_shape<'g>(_values: &()) -> BindingShape {
        BindingShape::Unit
    }
    fn collect_inputs(&self, _out: &mut Vec<BoundInput<'r>>) {}
    fn bind_values<'g>(&self, _ctx: &mut BindContext<'g>) {}
    fn collect_values<'g>(_values: (), _out: &mut Vec<Value<'g>>) {}
    fn rebuild_from_tensors(
        &self,
        _tensors: &[Tensor<'r>],
        _cursor: &mut usize,
    ) -> AuthorResult<Self> {
        Ok(())
    }
}

impl Sealed for SeqLayout {}
impl<'r> Bindings<'r> for SeqLayout {
    type Values<'g> = Seq<'g>;
    type Ownership = NotOwned;
    type Conditioning = PlainKind;
    fn is_owned_binding() -> bool {
        false
    }
    fn binding_shape(&self) -> BindingShape {
        BindingShape::Leaf
    }
    fn values_shape<'g>(_values: &Seq<'g>) -> BindingShape {
        BindingShape::Leaf
    }
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
        out.push(BoundInput::ScalarI64(self.total_len() as i64));
        for seg in self.segments() {
            out.push(BoundInput::ScalarI64(seg.len as i64));
        }
    }
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Seq<'g> {
        let total_val = ctx.next_value();
        let mut seg_vals = Vec::with_capacity(self.segments().len());
        for _ in self.segments() {
            seg_vals.push(ctx.next_value());
        }
        let recorder = ctx
            .recorder()
            .expect("SeqLayout binding requires active Ops recording context");
        Seq::from_bound_layout(recorder, self, total_val, &seg_vals)
    }
    fn collect_values<'g>(_values: Seq<'g>, _out: &mut Vec<Value<'g>>) {}
    fn rebuild_from_tensors(
        &self,
        _tensors: &[Tensor<'r>],
        _cursor: &mut usize,
    ) -> AuthorResult<Self> {
        Err(AuthorError::InvalidOp {
            op: "State".into(),
            detail: "State requires owned Tensor bindings, not SeqLayout metadata".into(),
        })
    }
}

impl<'r> Sealed for Tensor<'r> {}
impl<'r> Bindings<'r> for Tensor<'r> {
    type Values<'g> = Value<'g>;
    type Ownership = Owned;
    type Conditioning = PlainKind;
    fn binding_shape(&self) -> BindingShape {
        BindingShape::Leaf
    }
    fn values_shape<'g>(_values: &Value<'g>) -> BindingShape {
        BindingShape::Leaf
    }
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
        out.push(BoundInput::Tensor(self.clone()));
    }
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Value<'g> {
        ctx.next_value()
    }
    fn collect_values<'g>(values: Value<'g>, out: &mut Vec<Value<'g>>) {
        out.push(values);
    }
    fn rebuild_from_tensors(
        &self,
        tensors: &[Tensor<'r>],
        cursor: &mut usize,
    ) -> AuthorResult<Self> {
        let next = tensors
            .get(*cursor)
            .cloned()
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "Bindings::rebuild_from_tensors".into(),
                detail: format!("missing tensor at index {}", *cursor),
            })?;
        *cursor += 1;
        Ok(next)
    }
}

impl Sealed for f32 {}
impl<'r> Bindings<'r> for f32 {
    type Values<'g> = Value<'g>;
    type Ownership = NotOwned;
    type Conditioning = PlainKind;
    fn is_owned_binding() -> bool {
        false
    }
    fn binding_shape(&self) -> BindingShape {
        BindingShape::Leaf
    }
    fn values_shape<'g>(_values: &Value<'g>) -> BindingShape {
        BindingShape::Leaf
    }
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
        out.push(BoundInput::ScalarF32(*self));
    }
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Value<'g> {
        ctx.next_value()
    }
    fn collect_values<'g>(values: Value<'g>, out: &mut Vec<Value<'g>>) {
        out.push(values);
    }
    fn rebuild_from_tensors(
        &self,
        _tensors: &[Tensor<'r>],
        _cursor: &mut usize,
    ) -> AuthorResult<Self> {
        Err(AuthorError::InvalidOp {
            op: "State".into(),
            detail: "State requires owned Tensor bindings, not scalar f32 inputs".into(),
        })
    }
}

impl Sealed for i64 {}
impl<'r> Bindings<'r> for i64 {
    type Values<'g> = Value<'g>;
    type Ownership = NotOwned;
    type Conditioning = PlainKind;
    fn is_owned_binding() -> bool {
        false
    }
    fn binding_shape(&self) -> BindingShape {
        BindingShape::Leaf
    }
    fn values_shape<'g>(_values: &Value<'g>) -> BindingShape {
        BindingShape::Leaf
    }
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
        out.push(BoundInput::ScalarI64(*self));
    }
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Value<'g> {
        ctx.next_value()
    }
    fn collect_values<'g>(values: Value<'g>, out: &mut Vec<Value<'g>>) {
        out.push(values);
    }
    fn rebuild_from_tensors(
        &self,
        _tensors: &[Tensor<'r>],
        _cursor: &mut usize,
    ) -> AuthorResult<Self> {
        Err(AuthorError::InvalidOp {
            op: "State".into(),
            detail: "State requires owned Tensor bindings, not scalar i64 inputs".into(),
        })
    }
}

impl Sealed for Tokens {}
impl<'r> Bindings<'r> for Tokens {
    type Values<'g> = Value<'g>;
    type Ownership = NotOwned;
    type Conditioning = PlainKind;
    fn is_owned_binding() -> bool {
        false
    }
    fn binding_shape(&self) -> BindingShape {
        BindingShape::Leaf
    }
    fn values_shape<'g>(_values: &Value<'g>) -> BindingShape {
        BindingShape::Leaf
    }
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
        out.push(BoundInput::TokensI32(
            self.ids().iter().map(|&id| id as i32).collect(),
        ));
    }
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Value<'g> {
        ctx.next_value()
    }
    fn collect_values<'g>(values: Value<'g>, out: &mut Vec<Value<'g>>) {
        out.push(values);
    }
    fn rebuild_from_tensors(
        &self,
        _tensors: &[Tensor<'r>],
        _cursor: &mut usize,
    ) -> AuthorResult<Self> {
        Err(AuthorError::InvalidOp {
            op: "State".into(),
            detail: "State requires owned Tensor bindings, not Tokens data inputs".into(),
        })
    }
}

impl Sealed for StepInfo {}
impl<'r> Bindings<'r> for StepInfo {
    type Values<'g> = Step<'g>;
    type Ownership = NotOwned;
    type Conditioning = PlainKind;
    fn is_owned_binding() -> bool {
        false
    }
    fn binding_shape(&self) -> BindingShape {
        BindingShape::Leaf
    }
    fn values_shape<'g>(_values: &Step<'g>) -> BindingShape {
        BindingShape::Leaf
    }
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
        out.push(BoundInput::ScalarF32(self.sigma()));
        out.push(BoundInput::ScalarF32(self.sigma_next()));
        out.push(BoundInput::ScalarF32(self.dt()));
        out.push(BoundInput::ScalarF32(self.timestep()));
    }
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Step<'g> {
        let sigma = ctx.next_value();
        let sigma_next = ctx.next_value();
        let dt = ctx.next_value();
        let timestep = ctx.next_value();
        let ordinal = ctx.next_step_ordinal();
        Step::from_bind_context(
            self.clone(),
            sigma,
            sigma_next,
            dt,
            timestep,
            ordinal,
            ctx.dynamic_sink(),
            ctx.recorder(),
        )
    }
    fn collect_values<'g>(values: Step<'g>, out: &mut Vec<Value<'g>>) {
        out.push(values.sigma());
        out.push(values.sigma_next());
        out.push(values.dt());
        out.push(values.timestep());
    }
    fn rebuild_from_tensors(
        &self,
        _tensors: &[Tensor<'r>],
        _cursor: &mut usize,
    ) -> AuthorResult<Self> {
        Err(AuthorError::InvalidOp {
            op: "State".into(),
            detail: "State requires owned Tensor bindings, not StepInfo data inputs".into(),
        })
    }
}

impl<'r, T: Bindings<'r> + ?Sized> Sealed for &T {}
impl<'r, T: Bindings<'r> + ?Sized> Bindings<'r> for &T {
    type Values<'g> = T::Values<'g>;
    type Ownership = NotOwned;
    type Conditioning = T::Conditioning;
    fn is_owned_binding() -> bool {
        false
    }
    fn __guidance_spec(&self) -> Option<(Guidance, Interval)> {
        (**self).__guidance_spec()
    }
    fn binding_shape(&self) -> BindingShape {
        (**self).binding_shape()
    }
    fn values_shape<'g>(values: &Self::Values<'g>) -> BindingShape {
        T::values_shape(values)
    }
    fn __type_contains_guided() -> bool {
        T::__type_contains_guided()
    }
    fn contains_guided(&self) -> bool {
        (**self).contains_guided()
    }
    fn contains_nested_guided(&self) -> bool {
        (**self).contains_nested_guided()
    }
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
        (**self).collect_inputs(out);
    }
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Self::Values<'g> {
        (**self).bind_values(ctx)
    }
    fn collect_values<'g>(values: Self::Values<'g>, out: &mut Vec<Value<'g>>) {
        T::collect_values(values, out);
    }
    fn rebuild_from_tensors(
        &self,
        _tensors: &[Tensor<'r>],
        _cursor: &mut usize,
    ) -> AuthorResult<Self> {
        Err(AuthorError::InvalidOp {
            op: "State".into(),
            detail: "State requires owned Tensor bindings, not borrowed references".into(),
        })
    }
}

impl<'r, T: Bindings<'r>> Sealed for Option<T> {}
impl<'r, T: Bindings<'r>> Bindings<'r> for Option<T> {
    type Values<'g> = Option<T::Values<'g>>;
    type Ownership = T::Ownership;
    type Conditioning = PlainKind;
    fn is_owned_binding() -> bool {
        T::is_owned_binding()
    }
    fn binding_shape(&self) -> BindingShape {
        BindingShape::Option(self.as_ref().map(|v| Box::new(v.binding_shape())))
    }
    fn values_shape<'g>(values: &Self::Values<'g>) -> BindingShape {
        BindingShape::Option(values.as_ref().map(|v| Box::new(T::values_shape(v))))
    }
    fn __type_contains_guided() -> bool {
        T::__type_contains_guided()
    }
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
        if let Some(inner) = self {
            inner.collect_inputs(out);
        }
    }
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Self::Values<'g> {
        self.as_ref().map(|inner| inner.bind_values(ctx))
    }
    fn collect_values<'g>(values: Self::Values<'g>, out: &mut Vec<Value<'g>>) {
        if let Some(inner) = values {
            T::collect_values(inner, out);
        }
    }
    fn rebuild_from_tensors(
        &self,
        tensors: &[Tensor<'r>],
        cursor: &mut usize,
    ) -> AuthorResult<Self> {
        match self {
            None => Ok(None),
            Some(inner) => Ok(Some(inner.rebuild_from_tensors(tensors, cursor)?)),
        }
    }
}

impl<'r, T: Bindings<'r>> Sealed for Vec<T> {}
impl<'r, T: Bindings<'r>> Bindings<'r> for Vec<T> {
    type Values<'g> = Vec<T::Values<'g>>;
    type Ownership = T::Ownership;
    type Conditioning = PlainKind;
    fn is_owned_binding() -> bool {
        T::is_owned_binding()
    }
    fn binding_shape(&self) -> BindingShape {
        BindingShape::Vec(self.iter().map(T::binding_shape).collect())
    }
    fn values_shape<'g>(values: &Self::Values<'g>) -> BindingShape {
        BindingShape::Vec(values.iter().map(T::values_shape).collect())
    }
    fn __type_contains_guided() -> bool {
        T::__type_contains_guided()
    }
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
        for item in self {
            item.collect_inputs(out);
        }
    }
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Self::Values<'g> {
        self.iter().map(|item| item.bind_values(ctx)).collect()
    }
    fn collect_values<'g>(values: Self::Values<'g>, out: &mut Vec<Value<'g>>) {
        for item in values {
            T::collect_values(item, out);
        }
    }
    fn rebuild_from_tensors(
        &self,
        tensors: &[Tensor<'r>],
        cursor: &mut usize,
    ) -> AuthorResult<Self> {
        self.iter()
            .map(|item| item.rebuild_from_tensors(tensors, cursor))
            .collect()
    }
}

impl<'r, T: Bindings<'r, Conditioning = PlainKind>> Sealed for Guided<T> {}
impl<'r, T: Bindings<'r, Conditioning = PlainKind>> Bindings<'r> for Guided<T> {
    type Values<'g> = Branches<T::Values<'g>>;
    type Ownership = NotOwned;
    type Conditioning = GuidedKind;
    fn is_owned_binding() -> bool {
        false
    }
    fn __guidance_spec(&self) -> Option<(Guidance, Interval)> {
        Some((self.guidance, self.interval.clone()))
    }
    fn binding_shape(&self) -> BindingShape {
        BindingShape::Guided(
            Box::new(self.cond.binding_shape()),
            Box::new(self.uncond.binding_shape()),
        )
    }
    fn values_shape<'g>(values: &Self::Values<'g>) -> BindingShape {
        BindingShape::Guided(
            Box::new(T::values_shape(&values.cond)),
            Box::new(T::values_shape(&values.uncond)),
        )
    }
    fn __type_contains_guided() -> bool {
        true
    }
    fn contains_nested_guided(&self) -> bool {
        T::__type_contains_guided()
    }
    fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
        self.cond.collect_inputs(out);
        self.uncond.collect_inputs(out);
    }
    fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Branches<T::Values<'g>> {
        Branches {
            cond: self.cond.bind_values(ctx),
            uncond: self.uncond.bind_values(ctx),
        }
    }
    fn collect_values<'g>(values: Branches<T::Values<'g>>, out: &mut Vec<Value<'g>>) {
        T::collect_values(values.cond, out);
        T::collect_values(values.uncond, out);
    }
    fn rebuild_from_tensors(
        &self,
        _tensors: &[Tensor<'r>],
        _cursor: &mut usize,
    ) -> AuthorResult<Self> {
        Err(AuthorError::InvalidOp {
            op: "State".into(),
            detail: "State cannot wrap Guided<T> conditioning".into(),
        })
    }
}

macro_rules! fold_ownership {
    ($T:ident) => {
        $T::Ownership
    };
    ($T:ident, $($Rest:ident),+) => {
        <$T::Ownership as OwnershipKind>::And<fold_ownership!($($Rest),+)>
    };
}

macro_rules! impl_bindings_tuple {
    ($(($idx:tt, $T:ident)),+) => {
        impl<'r, $($T: Bindings<'r>),+> Sealed for ($($T,)+) {}
        impl<'r, $($T: Bindings<'r>),+> Bindings<'r> for ($($T,)+) {
            type Values<'g> = ($($T::Values<'g>,)+);
            type Ownership = fold_ownership!($($T),+);
            type Conditioning = PlainKind;
            fn is_owned_binding() -> bool {
                $($T::is_owned_binding())&&+
            }
            fn binding_shape(&self) -> BindingShape {
                BindingShape::Tuple(vec![$(self.$idx.binding_shape()),+])
            }
            fn values_shape<'g>(values: &Self::Values<'g>) -> BindingShape {
                BindingShape::Tuple(vec![$($T::values_shape(&values.$idx)),+])
            }
            fn __type_contains_guided() -> bool {
                $($T::__type_contains_guided())||+
            }
            fn collect_inputs(&self, out: &mut Vec<BoundInput<'r>>) {
                $(self.$idx.collect_inputs(out);)+
            }
            fn bind_values<'g>(&self, ctx: &mut BindContext<'g>) -> Self::Values<'g> {
                ($(self.$idx.bind_values(ctx),)+)
            }
            fn collect_values<'g>(values: Self::Values<'g>, out: &mut Vec<Value<'g>>) {
                $($T::collect_values(values.$idx, out);)+
            }
            fn rebuild_from_tensors(
                &self,
                tensors: &[Tensor<'r>],
                cursor: &mut usize,
            ) -> AuthorResult<Self> {
                Ok(($(self.$idx.rebuild_from_tensors(tensors, cursor)?,)+))
            }
        }
    };
}

impl_bindings_tuple!((0, A), (1, B));
impl_bindings_tuple!((0, A), (1, B), (2, C));
impl_bindings_tuple!((0, A), (1, B), (2, C), (3, D));
impl_bindings_tuple!((0, A), (1, B), (2, C), (3, D), (4, E));
impl_bindings_tuple!((0, A), (1, B), (2, C), (3, D), (4, E), (5, F));
impl_bindings_tuple!((0, A), (1, B), (2, C), (3, D), (4, E), (5, F), (6, G));
impl_bindings_tuple!(
    (0, A),
    (1, B),
    (2, C),
    (3, D),
    (4, E),
    (5, F),
    (6, G),
    (7, H)
);
