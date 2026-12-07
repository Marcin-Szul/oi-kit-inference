from pathlib import Path
p=Path('oi-kit-inference-backend-candle/src/quantized.rs')
s=p.read_text()
needle='            .to_dtype(dtype)?;\n            match bias {'
assert s.count(needle)==1
p.write_text(s.replace(needle,'''            .to_dtype(dtype)?;
            if std::env::var_os("TRACE166").is_some() {
                use std::sync::atomic::{AtomicUsize, Ordering};
                static COUNT: AtomicUsize = AtomicUsize::new(0);
                let idx = COUNT.fetch_add(1,Ordering::Relaxed);
                if idx < 7 {
                    for (suffix, t) in [("in",&input),("out",&output)] {
                        let v=t.flatten_all()?.to_vec1::<f32>()?;
                        std::fs::write(format!("/tmp/candle-mm{idx}-{suffix}.bin"),v.iter().flat_map(|x|x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
                    }
                }
            }
            match bias {'''))
p=Path('validation/gguf_reference.cpp')
s=p.read_text().replace('if (ask) return name ==', '''
                std::string weight = t->op == GGML_OP_MUL_MAT ? ggml_get_name(t->src[0]) : "";
                bool projection = weight.rfind("blk.0.",0)==0 && t->ne[1] == 20;
                if (ask) return projection || name ==''').replace('                if(t->op == GGML_OP_RMS_NORM)', '''
                if (projection) { dump(t->src[1],weight+"-in"); dump(t,weight+"-out"); }
                if(t->op == GGML_OP_RMS_NORM)''').replace('|| !ggml_is_contiguous(t)) std::abort();','|| !ggml_is_contiguous(t)) return;')
p.write_text(s)
p=Path('oi-kit-inference-backend-candle/src/tensor.rs')
s=p.read_text().replace('&& (crate::float_cpu::applies(&rotary)','&& (std::env::var_os("X86_ROPE").is_some() || crate::float_cpu::applies(&rotary)')
needle='        if width == features {\n            return Ok(rotated);'
assert s.count(needle)==1
p.write_text(s.replace(needle,'''        if std::env::var_os("TRACE166").is_some() && sequence==20 {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static COUNT: AtomicUsize = AtomicUsize::new(0);
            let idx = COUNT.fetch_add(1,Ordering::Relaxed);
            if idx<2 {
                for (suffix,t) in [("in",&*input.value),("out",&rotated)] {
                    let v=t.flatten_all()?.to_vec1::<f32>()?;
                    let logical: Vec<u8> = (0..v.len()).flat_map(|i| {
                        let j = ((i / width % rows) * sequence + i / (rows*width))*width + i%width;
                        v[j].to_le_bytes()
                    }).collect();
                    std::fs::write(format!("/tmp/candle-rope{idx}-{suffix}.bin"),logical).unwrap();
                }
            }
        }
'''+needle))
p=Path('validation/gguf_reference.cpp')
s=p.read_text().replace('if (ask) return projection ||', '''bool rope = t->op == GGML_OP_ROPE && (name == "Qcur-0" || name == "Kcur-0") && t->ne[2] == 20;
                if (ask) return rope || projection ||''').replace('if (t->ne[1] != 20) return true;', 'if (!rope && t->ne[1] != 20) return true;').replace('if (projection) { dump','if (rope) { dump(t->src[0],name+"-in"); dump(t,name+"-out"); }\n                if (projection) { dump')
p.write_text(s)
