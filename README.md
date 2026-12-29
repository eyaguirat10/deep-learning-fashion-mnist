# Fashion MNIST classifier

A small neural network that looks at a 28 by 28 picture of a piece of clothing and says which of ten classes it is.

![Pick an item from the rail and see what the network thinks](docs/screenshots/classifier.png)

**Made with** Python, TensorFlow and Keras, Streamlit and Plotly.

## Try it

- **Demo page:** download the repository and open `demo/index.html` in a browser. There is nothing to install. It shows eight test pictures with the saved outputs of the trained model.
- **Full app,** where you upload your own picture:
  ```bash
  pip install -r requirements.txt
  streamlit run streamlit_app.py
  ```

## The model

| | |
|---|---|
| Layers | 784 inputs, 256 and 128 neurons with ReLU, 10 outputs with softmax |
| Training | 10,000 pictures, 10 epochs, SGD |
| Validation accuracy | 85.2% |
| Accuracy on the 10,000 test pictures | 84.1% |

Shirts, pullovers and coats are the hardest to tell apart at this size. A convolutional network and the full 60,000 training pictures would be the next step.

## Where things are

| File | What it is |
|---|---|
| `Eya_Guirat_H1_ANN.ipynb` | Training, step by step |
| `model.h5` | The trained model |
| `scaler.npz` | Mean and scale of the training pictures, used by the app |
| `streamlit_app.py` | The app |
| `demo/index.html` | The demo page |
