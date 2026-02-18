# PrEDICT Proof of Concept
PrEDICT is a AI/ML model predicting incident in an Internet Service Provider
infrastructure. The model is trained on alarms logs collected via a monitoring
system in charge of assessing the state of the infrastructure by communicating
with the equipement of the network. This part of the repository gives an
overview on how PrEDICT work.


##  Overview

### Data Representation



### Workflow
![figure of the workflow of predict](predict_poc_workflow.png)

1. The WID and the number of windows selected via the web-app are given to the Executor.
2. The Executor the location on the disk of the selected windows from a file.
3. The Executor fecths the selected windows from the disk based on the known locations.
4. The Executor gives the windows to the model which predicts the problematic devices.
5. The Executor sends the results back to the web-app.
