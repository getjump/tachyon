//! `Compiled`: Rust graph functions traced by `mx::compile`.

use std::cell::Cell;
use std::rc::Rc;

use tachyon_core::DType;
use tachyon_mlx::{Compiled, MlxArray};

fn host(a: &MlxArray) -> Vec<f32> {
    a.astype(DType::F32).unwrap().to_vec_f32().unwrap()
}

#[test]
fn traces_once_per_shape_and_matches_eager() {
    let traces = Rc::new(Cell::new(0));
    let seen = Rc::clone(&traces);
    let f = Compiled::new(false, move |ins: &[MlxArray]| {
        seen.set(seen.get() + 1);
        // An elementwise chain with a cast, the kind compile fuses.
        let y = ins[0]
            .astype(DType::F32)?
            .multiply_scalar(2.0)?
            .add(&ins[1])?
            .erf()?;
        Ok(vec![y.astype(DType::BF16)?, ins[0].sum(&[-1], false)?])
    })
    .unwrap();
    let x = MlxArray::from_f32(&[2, 2], &[0.5, -1.0, 2.0, 0.25])
        .unwrap()
        .astype(DType::BF16)
        .unwrap();
    let b = MlxArray::from_f32(&[2, 2], &[0.1, 0.2, 0.3, 0.4]).unwrap();
    let out = f.call(&[&x, &b]).unwrap();
    let again = f.call(&[&x, &b]).unwrap();
    assert_eq!(traces.get(), 1, "same shapes must replay the tape");
    let eager = x
        .astype(DType::F32)
        .unwrap()
        .multiply_scalar(2.0)
        .unwrap()
        .add(&b)
        .unwrap()
        .erf()
        .unwrap()
        .astype(DType::BF16)
        .unwrap();
    assert_eq!(host(&out[0]), host(&eager));
    assert_eq!(host(&again[0]), host(&eager));
    assert_eq!(host(&out[1]), vec![-0.5, 2.25]);

    let x3 = MlxArray::from_f32(&[1, 3], &[1.0, 2.0, 3.0])
        .unwrap()
        .astype(DType::BF16)
        .unwrap();
    let b3 = MlxArray::from_f32(&[1, 3], &[0.0, 0.0, 0.0]).unwrap();
    f.call(&[&x3, &b3]).unwrap();
    assert_eq!(traces.get(), 2, "a new shape traces again");
}

#[test]
fn trace_errors_come_back_as_errors() {
    let f = Compiled::new(false, |_ins: &[MlxArray]| {
        Err(tachyon_core::Error::InvalidConfig("nope".into()))
    })
    .unwrap();
    let x = MlxArray::from_f32(&[1], &[1.0]).unwrap();
    let err = f.call(&[&x]).unwrap_err().to_string();
    assert!(err.contains("nope"), "{err}");
}
