# Work by others in DefectVision

| Part | Where it comes from | Licence |
|---|---|---|
| `models/yolo_defects.*` | Trained with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), starting from its `yolo11n` weights | AGPL-3.0 |
| The thinning table in `defectvision/measure.py` and `Measure.java` | [scikit-image](https://github.com/scikit-image/scikit-image), `_skeletonize_various_cy.pyx` | BSD-3-Clause, below |

The U-Net, the training pictures and the sample parts were made for this project. The pictures are
drawn by `defectvision/synth.py` and show no real parts.

The apps also contain the packages in `requirements.txt` (Windows), or OpenCV and ONNX Runtime
(Android). Their licence texts are inside the apps: open History, Totals or Limits, then
"Licences of the software inside" at the bottom.

## scikit-image

Copyright: 2009-2022 the scikit-image team

Redistribution and use in source and binary forms, with or without modification, are permitted
provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions
   and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions
   and the following disclaimer in the documentation and/or other materials provided with the
   distribution.
3. Neither the name of the University nor the names of its contributors may be used to endorse or
   promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR
IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND
FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER
IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
