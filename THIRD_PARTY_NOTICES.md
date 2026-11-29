# Third-Party Notices and Model Attributions

Omega-KWS bundles pre-exported runtime model weights and cohort embeddings
whose original components are distributed under their respective licenses:

1. **3D-Speaker CAM++ (`models/campplus_cn_common_fp32.onnx`)**
   - Source: Alibaba DAMO Academy / ModelScope 3D-Speaker (`speech_campplus_sv_zh_en_16k-common_advanced`)
   - License: Apache License 2.0 (Apache-2.0)
   - Usage: Stage 2 speaker verification embedding extractor (192-D, 0.800s window)

2. **WeSpeaker ResNet34-LM (`models/voxceleb_resnet34_LM.onnx`)**
   - Source: WeSpeaker VoxCeleb ResNet34-LM (`wenet-e2e/wespeaker`)
   - License: Apache License 2.0 (Apache-2.0)
   - Usage: Stage 2 speaker verification embedding extractor (256-D, 1.015s window)

3. **Multi-Condition Impostor Cohort (`models/mc_cohort_2320_fp16.npz`)**
   - Source: Derived float16 embedding vectors (580 speakers x 4 acoustic views = 2,320 vectors)
     computed from Mozilla Common Voice public-domain speech corpus
   - License: Creative Commons Zero v1.0 Universal (CC0-1.0)
   - Usage: Symmetric AS-Norm (`top_k=200`) cohort normalization without raw audio redistribution
