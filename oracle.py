from pathlib import Path
import sys
src=Path(sys.argv[1])
p=src/'ggml/src/ggml-cpu/repack.cpp'
s=p.read_text()
needle='        // If there are more than three rows in src1'
s=s.replace(needle,'''
        if (nrows == 20 && src0_start==0 && !strcmp(src0->name,"blk.0.attn_q.weight")) {
            static bool seen=false;
            if(!seen) {
                seen=true;
                auto dump=[](std::string name,const void *ptr,size_t bytes) {
                    std::ofstream("/tmp/oracle/" + name,std::ios::binary).write((const char*)ptr,bytes);
                };
                dump("q8pack",src1_ptr,20*src1_col_stride);
                dump("q4pack",src0_ptr,8*nb01);
                const size_t A=sizeof(block_q8_Kx4),B=sizeof(block_q4_Kx8);
                for(int prefix=1;prefix<=4;prefix++) for(int part=0;part<3;part++) {
                    std::vector<block_q4_Kx8> w(prefix);
                    memcpy(w.data(),src0_ptr,prefix*B);
                    for(auto &block:w) {
                        if(part==1) memset(block.dmin,0,sizeof(block.dmin));
                        if(part==2) memset(block.d,0,sizeof(block.d));
                    }
                    std::vector<block_q8_Kx4> a(5*prefix);
                    for(int i=0;i<5;i++) memcpy(a.data()+i*prefix,src1_ptr+i*4*A,prefix*A);
                    float o[160];
                    ggml_gemm_q4_K_8x8_q8_K(prefix*256,o,8,w.data(),a.data(),20,8);
                    dump("prefix-"+std::to_string(prefix)+"-"+std::to_string(part),o,sizeof(o));
                }
            }
        }
'''+needle)
p.write_text('#include <fstream>\n#include <vector>\n#include <string>\n'+s)
p=Path(sys.argv[2])/'validation/gguf_reference.cpp'
s=p.read_text().replace('        using Context =','''
        int phase=0;
        context_params.cb_eval_user_data = &phase;
        context_params.cb_eval = [](ggml_tensor * t, bool ask, void * data) -> bool {
            int phase=*(int*)data;
            std::string name=ggml_get_name(t);
            std::string w=t->op==GGML_OP_MUL_MAT ? ggml_get_name(t->src[0]) : "";
            if(ask) return t->type==GGML_TYPE_F32 && (w.rfind("blk.",0)==0 || name.ends_with("-0") || name.rfind("Qcur",0)==0 || name.rfind("Kcur",0)==0 || name.rfind("ffn_swiglu-",0)==0 || name.rfind("kqv_out-",0)==0 || name.rfind("ffn_inp-",0)==0 || name.rfind("ffn_norm-",0)==0 || name.rfind("attn_norm-",0)==0 || name.rfind("l_out-",0)==0 || name=="result_norm" || name=="result_output");
            if(t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t))return true;
            if(w.rfind("blk.",0)==0) name=w;
            if(name=="result_output") return true;
            std::string path="/tmp/oracle/"+std::to_string(phase)+"-"+name+"-"+ggml_op_name(t->op);
            std::vector<float> vals(ggml_nelements(t));
            ggml_backend_tensor_get(t,vals.data(),0,vals.size()*4);
            std::ofstream(path,std::ios::binary).write((const char*)vals.data(),4*vals.size());
            return true;
        };
        using Context =''').replace('            trace.invocation = greedy.size();','            phase=greedy.size();\n            trace.invocation = greedy.size();')
p.write_text(s)
