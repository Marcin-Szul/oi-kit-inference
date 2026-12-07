from pathlib import Path
p=Path('oi-kit-inference-backend-candle/src/operators.rs')
s=p.read_text()
key='        let inverse = rms_inverse(&grouped, &input.value, epsilon)?;'
s=s.replace(key,key+'''
        if std::env::var_os("TRACE166").is_some() && width == 1024 {
            use std::sync::atomic::{AtomicBool, Ordering};
            static SAVED: AtomicBool = AtomicBool::new(false);
            if !SAVED.swap(true, Ordering::SeqCst) {
                for (name,t) in [("input",input.value.clone()),("unit",grouped.broadcast_mul(&inverse)?),("scaled",grouped.broadcast_mul(&inverse)?.reshape(input.value.shape())?.broadcast_mul(&weight.unwrap().value)?)] {
                    let v=t.flatten_all()?.to_vec1::<f32>()?;
                    std::fs::write(format!("/tmp/candle-{name}.bin"),v.iter().flat_map(|x|x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
                }
            }
        }
''')
p.write_text(s)
p=Path('validation/gguf_reference.cpp')
s=p.read_text().replace('        using Context =','''
        if (std::getenv("TRACE166")) {
            context_params.cb_eval = [](ggml_tensor * t, bool ask, void *) -> bool {
                const std::string name = ggml_get_name(t);
                if (ask) return name == "attn_norm-0" || (t->op == GGML_OP_RMS_NORM && t->ne[0] == 1024);
                if (t->ne[1] != 20) return true;
                auto dump = [](ggml_tensor * t, std::string n) {
                    auto path = "/tmp/ref-" + n + ".bin";
                    if (std::ifstream(path).good()) return;
                    std::vector<float> v(ggml_nelements(t));
                    if(t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) std::abort();
                    ggml_backend_tensor_get(t,v.data(),0,v.size()*4);
                    std::ofstream(path,std::ios::binary).write(reinterpret_cast<const char*>(v.data()),v.size()*4);
                };
                if(t->op == GGML_OP_RMS_NORM) { dump(t->src[0],"input"); dump(t,"unit"); }
                if(name == "attn_norm-0") dump(t,"scaled");
                return true;
            };
        }
        using Context =''')
p.write_text(s)
