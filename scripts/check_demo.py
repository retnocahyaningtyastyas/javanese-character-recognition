"""Uji offline aplikasi dan kesetaraan keluaran pada data evaluasi."""
from io import BytesIO
from unittest.mock import patch
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from features import ROOT, df, work, sha, np, pd, K, pixels
from streamlit.testing.v1 import AppTest
import app


def check():
    results=pd.read_csv(ROOT/'results/metrics/final.csv')
    samples=df[df.split=='test'].path.tolist()
    data=(ROOT/samples[0]).read_bytes()
    f=BytesIO(data)
    f.name='aksara.jpg'
    with patch('streamlit.file_uploader',return_value=f):
        at=AppTest.from_file(str(ROOT/'app.py'),default_timeout=180).run()
        for name in app.MODEL_NAMES:
            r=results[(results.seed==42)&(results.optimizer==name)].iloc[0]
            meta=app.metadata(name)
            folder=work/r.location
            assert sha(app.resolve_model_path(name).read_bytes())==sha((folder/'model.keras').read_bytes())==meta['sha256']==r['hash']
            assert meta['id']==r.id
            net=app.load_trained_model(name)
            assert net.input_shape==(None,224,224,3) and net.output_shape==(None,20)
            x=np.concatenate([app.preprocess_image((ROOT/p).read_bytes(),name)[1] for p in samples])
            expected=np.stack([pixels(p,r['mode']) for p in samples])
            if not meta['embedded']:
                expected/=255
            np.testing.assert_array_equal(x,expected)
            probs=net.predict(x,batch_size=16,verbose=0)
            np.testing.assert_allclose(probs,np.load(folder/'test.npy'),atol=2e-5)
            at.radio[0].set_value(name).run()
            at.button[0].click().run()
            assert not at.exception and not at.error
            result=at.session_state.prediction_result
            assert result['model']==name and result['character']==app.CLASS_NAMES[probs[0].argmax()]
            assert abs(result['softmax_score']-probs[0].max())<2e-5
            assert any('Softmax score' in m.value and format(result['softmax_score'],'.2%') in m.value for m in at.markdown)
            print('OK',name,result)
            for invalid in [b'',b'broken']:
                try:
                    app.preprocess_image(invalid,name)
                except ValueError:
                    continue
                raise AssertionError('Input rusak diterima')
    bad=BytesIO(b'broken')
    bad.name='invalid.jpg'
    with patch('streamlit.file_uploader',return_value=bad):
        for name in app.MODEL_NAMES:
            at.radio[0].set_value(name).run()
            assert at.error and not at.exception and at.session_state.prediction_result is None
    print('OK input rusak')


if __name__=='__main__':
    check()
