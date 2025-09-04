import subprocess 
from scipy.stats import  levy_stable
import numpy as np 
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import random as rand 
import time
import pandas as pd
import os
import glob
import datetime
import torch
from matplotlib.animation import PillowWriter
#powershell command to run program in terminal
# python.exe "C:\Users\ayden\Documents\Coding\VSC\Monte Carlo\Monte Carlo with gradients with ADAGrad.py"

#Before running the python_path and script_path to the correct paths for your system
#THe python_path must be the file directory of the python executable of the environment you are using
#the script_path must be the file directory of the Potential Wells Generator script
#both must include the file they are directed at

fixed_time = [5,25,50,100,200,300,500,750,1000,1500,2000]
amount_of_times_to_run = 1 # set to 1 if only wants to run once, determines if the program will iterate over different time lengths
current_amount_of_times_run = 0# used for fixed_time index
#change these values to change the size of the graph
npy_file = True # set to True if you want graphs to be numpy files, False if you want them to be csv files
columns = [16, 20, 24, 32, 48,64,80,100,128,140,160,176,198] #change these values to change the size of the graph
rows =    [16, 20, 24, 32, 48,64,80,100,128,140,160,176,198] #change these values to change the size of the graph
amount_of_sizes_to_run = 1 #13 # set to 1 if only wants to run once, determines if the program will iterate over different particle sizes
current_amount_of_sizes_run = 0
kT_values = [25,15, 20, 25, 30,35] #change these values to change the kT values
amount_of_kT_values_to_run = 1 # set to 1 if only wants to run once, determines if the program will iterate over different kT values, average value of graph is 25
current_amount_of_kT_values_run = 0 # used for kT_values index
timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
timestamp = str(timestamp)+"-"+str(time.time_ns())
number_of_times_run = 0
max_number_of_times_run =1 # set to 1 if only wants to run once
list_of_time = []
list_of_frames = []
list_of_update_modes = []
list_of_deepest_well = []
#to change potential wells, change the values in the parenthesis in env_vars dictionary below
new_file = True # set to True if you want to create a new file for every run, False if you want to use an existing file
delete_graphs = True # set to True if you want to delete the generated graphs after running
def potential_wells_generator(new_file,columns, rows, current_amount_of_sizes_run,timestamp):
    if new_file:
        env_vars = {
            "npy_file": str(npy_file),
            "COLUMNS": str(columns[current_amount_of_sizes_run]),
            "ROWS": str(rows[current_amount_of_sizes_run]),
            "BACKGROUND": "17",
            "WALL": "100",
            "MAX_NUMBER_OF_LOOPS": str(max_number_of_times_run),
            "LOCATION_OF_LOWEST_WELL": "10,10",
            #"NUM_OF_ADDITIONAL_WELLS": str(25 * 25 // 45),
            "WIDTH_OF_DEEP_WELL": "3",
            "WIDTH_OF_THE_BOTTOM_OF_DEEP_WELL": "0",
            "MAX_WELL_WIDTH": "7",
            "RANDOM_WELL_FLAGS": "0",
            "MAX_RANDOM_WELLS": "20",
            "timestamp": str(timestamp),
            "LOCATION_OF_LOWEST_WELL_randomizer": "On", # change to "On" to randomize the location of the deepest well
        }
        python_path = r"C:\Users\ayden\Documents\Coding\VSC\.venv\Scripts\python.exe"
        script_path = r"C:\Users\ayden\Documents\Coding\VSC\Monte Carlo\Potential Wells Generator.py"
        env_vars.update(os.environ)
        subprocess.run([python_path, script_path], env=env_vars, check=True)

def initializer(graph):
    
    if npy_file:
        file = "Potential_Wells_" + str(number_of_times_run + 1) +"_"+ str(timestamp) + ".npy" #change this to the file you want to use
    else:
        file = "Potential_Wells_" + str(number_of_times_run + 1) +"_"+ str(timestamp) + ".csv" #change this to the file you want to use
    graph = np.loadtxt(file, delimiter=",")

    adjacent_graph = graph.copy() #used in determining adjacent values
    wall = 100 #change this to the wall value in the csv file 

    alphastable = False #change to True if you want to use the alphastable graph
    semirandom = True #change to True if you want to use the semirandom graph
    if alphastable:
        alpha = 0.5 #change this to change the alpha value of the levy stable distribution
        beta = 1 #change this to change the beta value of the levy stable distribution
        scale = 2.5 #change this to change the scale value of the levy stable distribution
        location = 0 #change this to change the location value of the levy stable distribution
        random_values = levy_stable.rvs(alpha, beta, loc=location, scale=scale, size=graph.shape)
        random_values [0,:]= 1
        random_values [:,0]= 1
        random_values [-1,:]= 1
        random_values [:,-1]= 1

        adjacent_graph = np.multiply(adjacent_graph,random_values) 
        
    elif semirandom:
        random_values = np.random.uniform(0.5, 2, size=graph.shape)  
        random_values [0,:]= 1
        random_values [:,0]= 1
        random_values [-1,:]= 1
        random_values [:,-1]= 1
        
        adjacent_graph = np.multiply(adjacent_graph,random_values) 
    #Gradient Matrixes
    left_gradient = np.zeros_like(graph)
    right_gradient = np.zeros_like(graph)
    up_gradient = np.zeros_like(graph)
    down_gradient = np.zeros_like(graph)

    left_gradient[:, 1:] = adjacent_graph[:, :-1] - adjacent_graph[:, 1:]
    right_gradient[:, :-1] = adjacent_graph[:, 1:] - adjacent_graph[:, :-1]
    up_gradient[1:, :] = adjacent_graph[:-1, :] - adjacent_graph[1:, :]
    down_gradient[:-1, :] = adjacent_graph[1:, :] - adjacent_graph[:-1]

    if True:
        #Initial variables
        num_particles = 1#total number of particles 
        numframes =  fixed_time[current_amount_of_times_run] #10000#max length of the program 
        kT = kT_values[current_amount_of_kT_values_run] #Boltzmann constant times temperature 
        percentage_threshhold = .9999 # used for percentage to select deepest well 
        add_amount = 10# amount to add 
        visited  = np.zeros_like(graph) # used for visited locations
        visited [0,:]= 1
        visited [:,0]= 1
        visited [-1,:]= 1
        visited [:,-1]= 1
        #Debugging variables 
        total_frames = 0 #Used for debugging to see how many frames were used 
        particle_locations_updater = True #change to "On" to update particle locations 
        update_mode = "adagrad" #change to "replace" or "multiply" or "add" or "adagrad"to change update mode 
        stay_put = True #Set to on if you want to be able to not move 
        pause = True #change to True to pause when all particles are at the lowest energy level 
        plot_particle_heatmap_trigger = False #change to True to plot the particle heatmap 
        no_plot = True # Set to True if you don't want to see the plot while running
        auto_close = True #change to True to close the matplot window after the animation is done 
        debugging_print = "File" #change to "Print" to print debugging, "File" to print file 
        gradient_plot = False #change to True to plot the gradient matrixes 
        interim_counter = True # set to True to see what iteration the program has done so far
        direct_locater = True # set to True to use the direct locateras opposed to taking the cumulative sum of the gradient matrixes
        percent_discovered = False # set to True to stop the program when the percentage of the graph that has been visited is greater than or equal to the percentage_threshhold
        intermediate_recorder = True # set to True to record the intermediate values of the particle minimums at a specified frame
        intermediate_record = [] # used for recording the intermediate values of the particle minimums
        #prob_at_min = [] # used for recording the probability at the minimum value
        amount_visited = []
        run_to_max_frames = True # set to True to run the program until the maximum number of frames is reached, False to run until the particles are at the lowest energy level
        late_move = True # set to True to move the particles after updating the gradients, False to move before updating the gradients
    # Adagrad 
    if update_mode == "adagrad":
        adagrad_lr = 0.01  # Learning rate
        adagrad_eps = 1e-6  # Smoothing term to avoid division by zero
        t_adjacent_graph = []
        optimizer = []
        for i in range(num_particles):
            t_adjacent_graph.append(torch.nn.Parameter(torch.from_numpy(adjacent_graph.astype(np.float32))))
            optimizer.append(torch.optim.Adagrad([t_adjacent_graph[i]], lr=adagrad_lr, eps=adagrad_eps))
    else:
        t_adjacent_graph  = optimizer=adagrad_lr=adagrad_eps = None
    #print (t_adjacent_graph)
    gradient_images = [] # used for updating the gradient matrixes 
    start_time = time.time()
    global animation_running
    animation_running = True
    #Initial particle positions
    max_xpos = (len(adjacent_graph))-2
    max_ypos = (len(adjacent_graph))-2
    #xpos_particles = [rand.randint(1, max_xpos) for i in range(num_particles)]
    #ypos_particles = [rand.randint(1, max_ypos) for i in range(num_particles)]
    xpos_particles = np.random.randint(1, max_xpos + 1, size=num_particles)
    ypos_particles = np.random.randint(1, max_ypos + 1, size=num_particles)
    particle_locations = []
    initial_xpos_particles = xpos_particles
    initial_ypos_particles = ypos_particles
    particle_count = np.zeros_like(adjacent_graph) #used for heatmap of particle density
    #Particle colors
    particles_colors = []
    for i in xpos_particles: 
        particles_colors.append('#%06X' % rand.randint(0, 0xFFFFFF))
    

    fig2, ax2 = plt.subplots()
    heatmap = ax2.imshow(adjacent_graph)
    initial_graph = ax2.scatter(xpos_particles, ypos_particles, color=particles_colors)
    ax2.set_title('Initial State with Heatmap')

    fig, ax = plt.subplots()
    heatmap = ax.imshow(graph)
    plt.colorbar(heatmap)
    scatter_plot = ax.scatter(xpos_particles, ypos_particles, color=particles_colors)
    
    if gradient_plot:
        fig_gradients, axs = plt.subplots(2, 2, figsize=(10, 10))
        gradients = [left_gradient, right_gradient, up_gradient, down_gradient]
        titles = ['Left Gradient', 'Right Gradient', 'Up Gradient', 'Down Gradient']
        for ax, gradient, title in zip(axs.ravel(), gradients, titles):
            im = ax.imshow(gradient, cmap='hot')
            ax.set_title(title)
            fig_gradients.colorbar(im, ax=ax)
            gradient_images.append(im)
            
    return adjacent_graph, num_particles, numframes, wall, kT, total_frames, particle_locations_updater, update_mode, pause, plot_particle_heatmap_trigger, start_time, max_xpos, max_ypos, xpos_particles, ypos_particles, particle_locations, initial_xpos_particles, initial_ypos_particles, particles_colors, fig2, ax2, heatmap, initial_graph, fig, ax, scatter_plot, auto_close, debugging_print, particle_count, up_gradient, down_gradient, left_gradient, right_gradient, gradient_images, gradient_plot, percentage_threshhold, add_amount, stay_put,no_plot,animation_running,interim_counter,direct_locater,intermediate_recorder,intermediate_record,run_to_max_frames,visited,amount_visited,percent_discovered, optimizer, t_adjacent_graph, late_move, adagrad_lr, adagrad_eps


def update_plot(frame):
    global xpos_particles, ypos_particles, total_frames, gradient_plot

    total_frames += 1
    if not late_move:
        directions = np.array([direction(i) for i in range(num_particles)])
        xpos_particles += directions[:, 0]
        ypos_particles += directions[:, 1]

        for i in range(num_particles):
            #xdirection, ydirection = direction(i)
            #xpos_particles[i] = xpos_particles[i] + xdirection
            #ypos_particles[i] = ypos_particles[i] + ydirection
            if direct_locater:
                particle_locations.append(adjacent_graph[ypos_particles[i],xpos_particles[i]])
            else:
                right_gradient_sum = 0 
                right_gradient_sum = np.cumsum(right_gradient, axis = 1)
                right_gradient_sum = np.hstack((right_gradient_sum[:, -1:], right_gradient_sum[:, :-1]))
                right_gradient_sum = right_gradient_sum + (wall - right_gradient_sum[ypos_particles[i],0])
                particle_locations.append(right_gradient_sum[ypos_particles[i], xpos_particles[i]])
    if particle_locations_updater:
        for i in range (len(particle_locations)): 
            visited[ypos_particles[i], xpos_particles[i]] = 1
            if update_mode == "adagrad":
                    optimizer[i].zero_grad()
                    loss = t_adjacent_graph[i][ypos_particles[i], xpos_particles[i]]
                    #print (loss)
                    print (t_adjacent_graph[i])
                    loss.backward()
                    #print (loss)
                    print (t_adjacent_graph[i])
                    optimizer[i].step()
                    #t_adjacent_graph[i][ypos_particles[i], xpos_particles[i]] = loss[0]
                    #print (optimizer[i])
                    #adjacent_graph = t_adjacent_graph[i].detach().numpy()
                    #left_gradient[:, 1:] = adjacent_graph[:, :-1] - adjacent_graph[:, 1:]
                    #right_gradient[:, :-1] = adjacent_graph[:, 1:] - adjacent_graph[:, :-1]
                    #up_gradient[1:, :] = adjacent_graph[:-1, :] - adjacent_graph[1:, :]
                    #down_gradient[:-1, :] = adjacent_graph[1:, :] - adjacent_graph[:-1]

            if (particle_locations[i] != min(particle_locations)) and particle_locations[i] != wall:
                if update_mode == "add":
                    left_gradient[ypos_particles[i], xpos_particles[i]+1] +=  add_amount
                    right_gradient[ypos_particles[i], xpos_particles[i]-1] +=  add_amount
                    up_gradient[ypos_particles[i]+1, xpos_particles[i]] +=  add_amount
                    down_gradient[ypos_particles[i]-1, xpos_particles[i]] +=  add_amount
                    left_gradient[ypos_particles[i], xpos_particles[i]] -=  add_amount
                    right_gradient[ypos_particles[i], xpos_particles[i]] -=  add_amount
                    up_gradient[ypos_particles[i], xpos_particles[i]] -=  add_amount
                    down_gradient[ypos_particles[i], xpos_particles[i]] -=  add_amount
                    adjacent_graph[ypos_particles[i], xpos_particles[i]] = adjacent_graph[ypos_particles[i], xpos_particles[i]] + 10

                elif update_mode == "replace":
                    adjacent_graph[ypos_particles[i], xpos_particles[i]] = 200
                elif update_mode == "multiply":
                    left_gradient[ypos_particles[i], xpos_particles[i]+1] +=  adjacent_graph[ypos_particles[i], xpos_particles[i]] * 2
                    right_gradient[ypos_particles[i], xpos_particles[i]-1] +=  adjacent_graph[ypos_particles[i], xpos_particles[i]] * 2
                    up_gradient[ypos_particles[i]+1, xpos_particles[i]] +=  adjacent_graph[ypos_particles[i], xpos_particles[i]] * 2
                    down_gradient[ypos_particles[i]-1, xpos_particles[i]] +=  adjacent_graph[ypos_particles[i], xpos_particles[i]] * 2
                    left_gradient[ypos_particles[i], xpos_particles[i]] -=  adjacent_graph[ypos_particles[i], xpos_particles[i]] * 2
                    right_gradient[ypos_particles[i], xpos_particles[i]] -=  adjacent_graph[ypos_particles[i], xpos_particles[i]] * 2
                    up_gradient[ypos_particles[i], xpos_particles[i]] -=  adjacent_graph[ypos_particles[i], xpos_particles[i]] * 2
                    down_gradient[ypos_particles[i], xpos_particles[i]] -=  adjacent_graph[ypos_particles[i], xpos_particles[i]] * 2
                    adjacent_graph[ypos_particles[i], xpos_particles[i]] = adjacent_graph[ypos_particles[i], xpos_particles[i]] * 2
                #elif update_mode == "adagrad":
                #    optimizer[i].zero_grad()
                #    loss = t_adjacent_graph[i][ypos_particles[i], xpos_particles[i]]
                #    loss.backward()
                #    optimizer[i].step()
                #    #adjacent_graph = t_adjacent_graph[i].detach().numpy()
                #    #left_gradient[:, 1:] = adjacent_graph[:, :-1] - adjacent_graph[:, 1:]
                #    #right_gradient[:, :-1] = adjacent_graph[:, 1:] - adjacent_graph[:, :-1]
                #    #up_gradient[1:, :] = adjacent_graph[:-1, :] - adjacent_graph[1:, :]
                #    #down_gradient[:-1, :] = adjacent_graph[1:, :] - adjacent_graph[:-1]

    if intermediate_recorder and ((frame % 25 == 0) or (frame == 10)or (frame == 1)):
        current_minimum = 100000000
        for i in range(adjacent_graph.shape[0]):
            for j in range(adjacent_graph.shape[1]):
                if visited[i,j] == 1 and adjacent_graph[i,j] < current_minimum:
                    current_minimum = adjacent_graph[i,j]
        intermediate_record.append(current_minimum)
    if intermediate_recorder and ((frame % 25 == 0) or (frame == 10)or (frame == 1)):
        amount_visited.append(np.mean(visited))

    if pause:
        particle_count = np.zeros_like(adjacent_graph)
        np.add.at(particle_count, (ypos_particles, xpos_particles), 1)
        particle_count2 = particle_count.flatten()
        weights = boltzmann_weight(-particle_count2)  # Perform element-wise operation directly
        probabilities = weights / weights.sum()  # Normalize weights to get probabilities
        location_of_deepest_well = np.unravel_index(np.argmin(graph), np.array(graph).shape)
        prob_at_min = probabilities[location_of_deepest_well[0] * columns[current_amount_of_sizes_run] + location_of_deepest_well[1]]

        if ((np.max(probabilities)) > percentage_threshhold and (not run_to_max_frames) and (not percent_discovered)) or frame == numframes - 1 or (np.mean(visited) >= percentage_threshhold and percent_discovered and not run_to_max_frames):
            if not no_plot:
                anim.event_source.stop()
            global animation_running
            animation_running = False
            particle_count = np.zeros_like(adjacent_graph)
            for i in range(num_particles):
                particle_count[ypos_particles[i], xpos_particles[i]] += 1
            
            if  no_plot:
                plt.ion()
            if (not no_plot) and (plot_particle_heatmap_trigger):
                plot_particle_heatmap(particle_count)
            if not percent_discovered:
                assessed_location = np.unravel_index(np.argmax(particle_count), np.array(particle_count).shape)
                location_of_deepest_well = np.unravel_index(np.argmin(graph), np.array(graph).shape)
                min_value = min(particle_locations)            
            else:
                current_minimum = 100000000
                for i in range(adjacent_graph.shape[0]):
                    for j in range(adjacent_graph.shape[1]):
                        if visited[i,j] == 1 and adjacent_graph[i,j] < current_minimum:
                            current_minimum = adjacent_graph[i,j]
                min_value = current_minimum
                if min_value == 0:
                    assessed_location = np.unravel_index(np.argmin(graph), np.array(graph).shape)
                else:
                    assessed_location = np.unravel_index(np.argmax(particle_count), np.array(particle_count).shape)
            if location_of_deepest_well == assessed_location:
                correct_location =  1
            else:
                correct_location = 0
            list_of_deepest_well.append(np.max(particle_count))
            if debugging_print == "File":
                file = "Monte_Carlo_Output_"+ str(timestamp)+"_"+str(current_amount_of_sizes_run)+str(current_amount_of_times_run)+str(current_amount_of_kT_values_run)+".csv"
                output = [num_particles, stay_put, graph.shape[0] * graph.shape[1], add_amount ,time.time()-start_time, total_frames, numframes,np.max(particle_count), correct_location, np.max(probabilities),min_value,intermediate_record,amount_visited, prob_at_min,kT]
                df = pd.DataFrame([output])
                if number_of_times_run == 0:
                    header = ["number of particles","Whether you can stay put" ,"area of graph","Amount added per tick" ,"total amount of time", "total amount of frames","max amount of frames", "amount in deepest well", "if location was correct (1 if correct, 0 if wrong)", "confidence","minimum value discovered","Intermediate minimums","Percentage visited","confidence at zero","kT"]
                    df.to_csv(file, index=False, header=header, mode='w')
                else:
                    df.to_csv(file, index=False, header=False, mode='a')

            if auto_close:
                plt.close("all")


    scatter_plot.set_offsets(np.c_[xpos_particles, ypos_particles])
    heatmap.set_data(adjacent_graph)
    particle_locations.clear()

    if gradient_plot:
        gradient_images[0].set_data(left_gradient)
        gradient_images[1].set_data(right_gradient)
        gradient_images[2].set_data(up_gradient)
        gradient_images[3].set_data(down_gradient)
    if late_move:
        directions = np.array([direction(i) for i in range(num_particles)])
        xpos_particles += directions[:, 0]
        ypos_particles += directions[:, 1]

        for i in range(num_particles):
            if direct_locater:
                particle_locations.append(adjacent_graph[ypos_particles[i],xpos_particles[i]])
            else:
                right_gradient_sum = 0 
                right_gradient_sum = np.cumsum(right_gradient, axis = 1)
                right_gradient_sum = np.hstack((right_gradient_sum[:, -1:], right_gradient_sum[:, :-1]))
                right_gradient_sum = right_gradient_sum + (wall - right_gradient_sum[ypos_particles[i],0])
                particle_locations.append(right_gradient_sum[ypos_particles[i], xpos_particles[i]])


    return scatter_plot, heatmap, *gradient_images

def plot_particle_heatmap(particle_count):
    plt.figure()
    plt.imshow(particle_count, cmap='hot', interpolation='nearest')
    plt.colorbar()
    plt.title('Particle Density Heatmap')
    plt.show()

def frame_generator():
    frame =0
    while animation_running and (frame < numframes):
        if not animation_running:
            break
        update_plot(frame)  
        
        yield frame
        frame += 1

def boltzmann_weight(energy):
    energy = np.clip(energy, -700, 700)
    return np.exp(-energy / kT)



def delete_generated_graphs():
    files_to_delete = glob.glob("Potential_Wells_*"+ timestamp+".csv")  # Match all files with the naming pattern
    for file in files_to_delete:
        try:
            os.remove(file)
            #print(f"Deleted: {file}")
        except Exception as e:
            print(f"Error deleting {file}: {e}")
    files_to_delete = glob.glob("temp_animation_"+str(timestamp)+"_.gif")
    for file in files_to_delete:
        try:
            os.remove(file)
            #print(f"Deleted: {file}")
        except Exception as e:
            print(f"Error deleting {file}: {e}")


def direction(i):
    if not update_mode == "adagrad":
        #up, down, left, right 
        wall_detector = [adjacent_graph[ypos_particles[i]-1, xpos_particles[i]], adjacent_graph[ypos_particles[i]+1, xpos_particles[i]], adjacent_graph[ypos_particles[i], xpos_particles[i]+1], adjacent_graph[ypos_particles[i], xpos_particles[i]-1], adjacent_graph[ypos_particles[i], xpos_particles[i]]]
        global adjacent
        adjacent = [up_gradient[ypos_particles[i], xpos_particles[i]], down_gradient[ypos_particles[i], xpos_particles[i]], left_gradient[ypos_particles[i], xpos_particles[i]], right_gradient[ypos_particles[i], xpos_particles[i]]]

    else:
        wall_detector = [t_adjacent_graph[i][ypos_particles[i]-1, xpos_particles[i]].item(), t_adjacent_graph[i][ypos_particles[i]+1, xpos_particles[i]].item(), t_adjacent_graph[i][ypos_particles[i], xpos_particles[i]+1].item(), t_adjacent_graph[i][ypos_particles[i], xpos_particles[i]-1].item(), t_adjacent_graph[i][ypos_particles[i], xpos_particles[i]].item()]
        adjacent = [t_adjacent_graph[i][ypos_particles[i]-1, xpos_particles[i]].item() - t_adjacent_graph[i][ypos_particles[i], xpos_particles[i]].item(), t_adjacent_graph[i][ypos_particles[i]+1, xpos_particles[i]].item() - t_adjacent_graph[i][ypos_particles[i], xpos_particles[i]].item(), t_adjacent_graph[i][ypos_particles[i], xpos_particles[i]-1].item() - t_adjacent_graph[i][ypos_particles[i], xpos_particles[i]].item(), t_adjacent_graph[i][ypos_particles[i], xpos_particles[i]+1].item() - t_adjacent_graph[i][ypos_particles[i], xpos_particles[i]].item()]
    if stay_put and (not update_mode == "adagrad"):
        adjacent = np.append(adjacent, 0)
    max_energy = np.max(adjacent)
    weights = boltzmann_weight(adjacent - max_energy)  # Perform element-wise operation directly
    probabilities = weights / weights.sum()  # Normalize weights to get probabilities
    if stay_put and (not update_mode == "adagrad"):
        move = np.random.choice(['up', 'down', 'left', 'right', "stay"], p=probabilities)
    else:
        move = np.random.choice(['up', 'down', 'left', 'right'], p=probabilities)

    xdirection = 0
    ydirection = 0
    if move == 'up' and wall_detector[0] != wall:
        xdirection = 0
        ydirection = -1
        #print("Up")
    elif move == 'down' and wall_detector[1] != wall:
        xdirection = 0
        ydirection = 1
        #print("Down")
    elif move == 'right' and wall_detector[2] != wall:
        xdirection = 1
        ydirection = 0
        #print("Right")
    elif move == 'left' and wall_detector[3] != wall: 
        xdirection = -1
        ydirection = 0
        #print("Left")
    else:
        xdirection = 0
        ydirection = 0
    
    return xdirection, ydirection

while current_amount_of_kT_values_run < amount_of_kT_values_to_run:
    while current_amount_of_times_run < amount_of_times_to_run:
        while current_amount_of_sizes_run < amount_of_sizes_to_run:
            
            potential_wells_generator(new_file,columns, rows, current_amount_of_sizes_run,timestamp)
            
            
            while number_of_times_run < max_number_of_times_run:
                if new_file and npy_file:
                    file = "Potential_Wells_" + str(number_of_times_run + 1)+ "_"+ str(timestamp)+ ".npy" #change this to the file you want to use
                elif new_file and not npy_file:
                    file = "Potential_Wells_" + str(number_of_times_run + 1)+ "_"+ str(timestamp)+ ".csv"
                elif not new_file and npy_file:
                    file = "Potential_Wells_1.npy"
                else:
                    file = "Potential_Wells_1.csv"
                graph = np.loadtxt(file, delimiter=",")

                adjacent_graph, num_particles, numframes, wall, kT, total_frames, particle_locations_updater, update_mode, pause, plot_particle_heatmap_trigger, start_time, max_xpos, max_ypos, xpos_particles, ypos_particles, particle_locations, initial_xpos_particles, initial_ypos_particles, particles_colors, fig2, ax2, heatmap, initial_graph, fig, ax, scatter_plot, auto_close, debugging_print, particle_count, up_gradient, down_gradient, left_gradient, right_gradient, gradient_images, gradient_plot, percentage_threshhold, add_amount , stay_put,no_plot,animation_running, interim_counter,direct_locater,intermediate_recorder,intermediate_record,run_to_max_frames,visited,amount_visited,percent_discovered,optimizer, t_adjacent_graph, late_move,adagrad_lr, adagrad_eps= initializer(graph)
                if not no_plot :
                    anim = animation.FuncAnimation(fig, update_plot, frames=numframes, blit=True, interval=5000000, repeat=False) #interval in milliseconds
                    plt.show() 
                else:
                    writer = PillowWriter(fps=60)
                    with writer.saving(fig, "temp_animation_"+str(timestamp) +"_.gif", dpi=100):
                        for frame in frame_generator():
                            
                            writer.grab_frame()  
                        
                if interim_counter:
                    print ("Number of times run" + str(number_of_times_run+1))
                list_of_time.append(time.time()-start_time)
                list_of_frames.append(total_frames)
                list_of_update_modes.append(update_mode)
                #list_of_deepest_well.append(np.max(particle_count))
                number_of_times_run += 1
            if delete_graphs:
                delete_generated_graphs()
            current_amount_of_sizes_run += 1
            if interim_counter:
                print ("Number of sizes run " + str(current_amount_of_sizes_run))
            number_of_times_run = 0
        current_amount_of_sizes_run = 10
        number_of_times_run = 0
        current_amount_of_times_run += 1
        print ("Number of different times run " + str(current_amount_of_times_run))
    number_of_times_run = 0
    current_amount_of_sizes_run = 10
    current_amount_of_times_run = 0
    current_amount_of_kT_values_run += 1
    print ("Number of different kT values run " + str(current_amount_of_kT_values_run))
    if delete_graphs:
        delete_generated_graphs()