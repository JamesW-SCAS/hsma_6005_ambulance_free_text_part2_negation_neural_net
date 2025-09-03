# Readme for HSMA project
# 6005_improving_ambulance_care_fast_feedback_quality_care_indicators
## Part 2 - Neural Network element

This project aims to speed up feedback to Ambulance crews following 
on from Cardiac Arrest incidents.  The code looks for key phrases that we would
hope to find in clinical notes from such incidents, and tests whether the crew
performed the action or not.

### This project has two repos:
1) NLP repo that labels the free-text data, and creates training data for 
a neural network

2) Neural Net repo that uses the output from repo 1 and uses it when training
a custom neural network designed to look for negation in free-text, e.g. "
I did not administer Oxygen"

## This is repo 2 - Neural Network element
The work flow of the second repo is as follows:
1) train_data_prep.ipynb - this notebook takes the raw labelled training data 
from repo1, and formats the sentences and their negation labels as training
data for a Tensorflow neural network.
2) neg_neural_net_tfdataset_api.py - this Python file produces a trained custom
neural network that has been trained to look for negation in free-text senteces.
3) testbed_model_prediction.py - this Python file takes the trained model from
step 2 and runs it on data; NB this data has been labelled using the NLP code in 
repo1.  The neural network then makes predictions on whether the label (clinical 
action) was taken or not.

### In deployment, our data would be labelled using the NLP code from repo 1,
### and then the trained neural network from repo 2 step 3 would be used to look
### for negation of the clinical action.  The resulting dataframe would be the 
### training data handed to our clinical audit team.

#### Should the neural network need tuning, the process could be repeated.
### The code was written to be added to:
#### Further rules to detect more clinical actions could be added to the repo 1 
#### SpaCy code.
#### testbed_model_prediction.py was built so that extra free-text columns can 
#### be tested by simply adding the column name to a list.
