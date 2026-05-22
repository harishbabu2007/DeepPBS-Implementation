# DeepPBS Implementation

In this repo I have done a basic implementation of DeepPBS Model.

However, the data preprocessing parts have not been implemented. Hence to inference this model, the preprocessed npz files need to be with the sampling directory.

This implementation also skips calcuation of Relative Importance score (RI score).

**For Sampling and testing out the application, I have added a few preprocessed npz files of some DNA-protein Co-Crystals.**


## How to inference
First, download the required dependencies into your prefered virtual environment using the ```requirements.txt```

Download the model checkpoint file from the **latest release** and store it in ```checkpoints``` directory in the parent directory itself.

To inference the model, run the ```inference.py```.

**NOTE** The inference.py inferences the binding specificity only for one random item in the **samples** folder. and hence its recommended to go through the inference.py in case a user needs to satisfy more use-cases.
