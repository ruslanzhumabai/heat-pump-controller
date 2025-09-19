# heat-pump-controller
Simulation and control of a residential heat pump system. Includes PID and AI-based controllers implemented in Python, with GUI for scenario testing and energy analysis.
How to run
Make sure you have Python 3.10–3.12 installed.
Install the required libraries:
pip install numpy pandas matplotlib pytz tkinter stable-baselines3 torch gymnasium
numpy, pandas, matplotlib, pytz — core calculations and plotting
tkinter — GUI (already included with Python on Windows; on Linux: sudo apt install python3-tk)
stable-baselines3, torch — AI controller (PPO training and running)
gymnasium — environment interface for training AI
Start the interface with:
python main_interface.py
