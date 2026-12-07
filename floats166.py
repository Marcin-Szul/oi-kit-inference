from pathlib import Path
p=Path('oi-kit-inference-backend-candle/src/float_cpu.rs')
s=p.read_text()
needle='pub(crate) fn softmax(input: &Tensor) -> Result<Tensor> {'
s=s.replace(needle,needle+'''
    if cfg!(target_arch="x86_64") {
        return map_rows(input, |row| {
            let max=row.iter().copied().fold(f32::NEG_INFINITY,f32::max);
            let mut mass=0.0f64;
            for chunk in row.chunks_mut(8) {
                let mut v=[0.;8];
                for (i,x) in chunk.iter_mut().enumerate() {
                    *x=oi_kit_inference_nn::arithmetic::ordered_f32::exp(*x-max);
                    v[i]=*x;
                }
                mass+=f64::from(((v[0]+v[4])+(v[2]+v[6]))+((v[1]+v[5])+(v[3]+v[7])));
            }
            let inv=mass.recip() as f32;
            for x in row { *x*=inv; }
        });
    }''')
needle='    let left_strides = left_layout.stride();'
s=s.replace(needle,'''    let dot = if cfg!(target_arch="x86_64") {
        let lanes8 = rows>1 && (!rhs_rows || std::env::var_os("QK8").is_some());
        if lanes8 { x86_attention_dot::<8> } else { x86_attention_dot::<32> }
    } else {dot};
'''+needle,1)
needle='pub(crate) fn attention_product('
s=s.replace(needle,'''fn x86_attention_dot<const N:usize>(l:&[f32],r:&[f32],strides:[usize;2],width:usize)->f32{
    let mut v=[0.0;N];
    for i in 0..width {v[i%N] = l[i*strides[0]].mul_add(r[i*strides[1]],v[i%N]);}
    let mut step=N/2;
    while step>=4 { for i in 0..step {v[i]+=v[i+step];} step/=2; }
    if N==8 { (v[0]+v[2])+(v[1]+v[3]) } else { (v[0]+v[1])+(v[2]+v[3]) }
}

'''+needle)
s=s.replace('let tables = oi_kit_inference_nn::arithmetic::recurrent_rotary_tables(\n        sequence, width, base, scale, offset,\n    );','let tables: Vec<_> = oi_kit_inference_nn::arithmetic::recurrent_rotary_pairs_with(sequence,width,base,scale,offset,Some(f32::sin_cos)).collect();\n    let mode=std::env::var("ROPE_MODE").unwrap_or_default();')
s=s.replace('data[a] = x.mul_add(cos, -(y * sin));','data[a] = if mode.contains("s") { (-y).mul_add(sin,x*cos) } else if mode.contains("n") {x*cos-y*sin} else {x.mul_add(cos,-(y*sin))};').replace('data[b] = x.mul_add(sin, y * cos);','data[b] = if mode.contains("c") {y.mul_add(cos,x*sin)} else if mode.contains("m") {x*sin+y*cos} else {x.mul_add(sin,y*cos)};')
p.write_text(s)
p=Path('oi-kit-inference-backend-candle/src/operators.rs')
s=p.read_text().replace('if crate::float_cpu::applies(input) {\n        crate::float_cpu::silu(input)','if std::env::var_os("X86_FLOAT").is_some() && input.dtype()==DType::F32 && input.device().is_cpu() {\n        crate::float_cpu::silu(input)')
p.write_text(s)
p=Path('oi-kit-inference-backend-candle/src/tensor.rs')
s=p.read_text().replace('let arm_f32 = crate::float_cpu::applies(queries);','let arm_f32 = std::env::var_os("X86_FLOAT").is_some() && queries.dtype()==DType::F32 && queries.device().is_cpu();')
p.write_text(s)
