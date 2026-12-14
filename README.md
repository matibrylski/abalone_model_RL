#abalone_model_RL
This is a repository of my first reinforcement learning model for playing the game Abalone.

After experiencing the recent death of formal mathematics that I love, I decided to explore machine learning. I completed a couple of courses on deeplearning.ai - the Machine Learning Specialisation, Deep Learning Specialisation, Mathematics for Data Science and Machine Learning, and PyTorch for Deep Learning, and also Bluedot Impact Courses in AI Safety - Future of AI, AGI Strategy, and Technical AI Safety.

I am thrilled to say that I have started making some small projects. 

Here are the descriptions of the following files:
 - game_code.py: encodes the rules of the Abalone game 
 main_neural_net.py: where the actual training takes place. Hyperparameters can easily be changed at the top, and custom architectures can be created (by creating a model class and adding it to the "load_network" function).
 - play_the_net.py: where you can play with the model in the terminal. Unfortunately, it is not foolproof, so be careful.
 - abalone_gui_by_claude.py: A nice Pygame GUI made entirely by Claude to play with the model. I suggest just using this. You can change the model through the MODELINUSE parameter at the top.
 - summaries.ipynb: a short Jupyter notebook to view model summaries.
 ./models: the folder containing the .pt model files.
   
