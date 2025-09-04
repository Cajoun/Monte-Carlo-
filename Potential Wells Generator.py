import pandas as pd
import numpy as np
import random as rand
import os
import time

#contain the parameters for the potential wells generator
if "parameters" == "parameters":
    # if running outside of Monte Carlo simulation, set the parameters that are after the comma, for location of the deepest well change the numbers in "10,10"
    npy_file = bool(os.getenv(("NPY_FILE"), False)) # name of the numpy file to be generated
    columns = int(os.getenv("COLUMNS", 10)) # number of columns in the array
    rows = int(os.getenv("ROWS", 10)) # number of rows in the array
    background = int(os.getenv("BACKGROUND", 17)) # value of background potential
    wall = int(os.getenv("WALL", 100)) # value of outer wall
    max_number_of_loops = int(os.getenv("MAX_NUMBER_OF_LOOPS", 10)) # number of potential wells to generate
    location_of_lowest_well = tuple(map(int, os.getenv("LOCATION_OF_LOWEST_WELL", "3,3").split(","))) # starts at index starts at (0,0) ex. (20,20) is located at 21,21 (at least in excel), if no deepest well is desired, set to (0,0)
    num_of_additional_wells = int(os.getenv("NUM_OF_ADDITIONAL_WELLS", columns * rows // 45)) # number of wells not including the deepest well
    width_of_deep_well = int(os.getenv("WIDTH_OF_DEEP_WELL", 3)) # width of the deepest well, if no deepest well is desired set to 0
    width_of_the_bottom_of_deep_well = int(os.getenv("WIDTH_OF_THE_BOTTOM_OF_DEEP_WELL", 0)) # width of the bottom of the deepest well
    max_well_width = int(os.getenv("MAX_WELL_WIDTH", 7)) # max width of the additional wells
    random_well_flags = int(os.getenv("RANDOM_WELL_FLAGS", 0)) # if 0 follows designated num of addition wells, if 1 randomizes the number of additional wells between 0 and max random wells
    max_random_wells = int(os.getenv("MAX_RANDOM_WELLS", 20)) # max number of random wells
    LOCATION_OF_LOWEST_WELL_randomizer = str(os.getenv("LOCATION_OF_LOWEST_WELL_RANDOMIZER", "On")) # if On randomizes the location of the deepest well
    timestamp = str(os.getenv("timestamp",time.strftime("%Y%m%d-%H%M%S")))
def generate():
    global number_of_loops
    global width_of_deep_well
    global num_of_additional_wells
    global location_of_lowest_well
    if LOCATION_OF_LOWEST_WELL_randomizer == "On":
        location_of_lowest_well = (rand.randint(1, rows-2), rand.randint(1, columns-2))
    local_width_of_deep_well = width_of_deep_well
    array = np.zeros((rows,columns))
    array = array + background
    if random_well_flags == 1:
        num_of_additional_wells = rand.randint(0, max_random_wells)
    for i in range(num_of_additional_wells):
        row = rand.randint(1, rows-1)
        col = rand.randint(1, columns-1)
        well_width = rand.randint(1, max_well_width)
        mountain = rand.randint(0,8)
        for k in range (well_width):
            if well_width ==  max_well_width:
                value = rand.randint(background, wall-1) 
            elif mountain == 8:
                value= background + background/(well_width +1) + rand.randint(-4, 2)
            else:
                value=background - background/(well_width +1) + rand.randint(-2, 2)
            for i in range(0-well_width, 1 + well_width):
                for j in range(0-well_width, 1+well_width):
                    new_row, new_col = row + i, col + j
                    if 0 <= new_row < rows and 0 <= new_col < columns:
                        array[new_row, new_col] = value  
            well_width -= 1
        array [row, col] = value
    
    row, col = location_of_lowest_well
    for k in range (local_width_of_deep_well):
        mountain_deepest_well = rand.randint(0,10)
        if mountain == 10:
            value_deep = rand.randint(background, wall-1)
        else:
            value_deep = background - background/(local_width_of_deep_well +1) + rand.randint(-2, 2)
        for i in range(0-local_width_of_deep_well, 1 + local_width_of_deep_well):
            for j in range(0-local_width_of_deep_well, 1+local_width_of_deep_well):
                new_row, new_col = row + i, col + j
                if 0 <= new_row < rows and 0 <= new_col < columns:
                    array[new_row, new_col] = value_deep 
        local_width_of_deep_well -= 1
        array [location_of_lowest_well] = 0
    for k in range (width_of_the_bottom_of_deep_well):
        for i in range(0-width_of_the_bottom_of_deep_well, 1 + width_of_the_bottom_of_deep_well):
            for j in range(0-width_of_the_bottom_of_deep_well, 1+width_of_the_bottom_of_deep_well):
                new_row, new_col = row + i, col + j
                if 0 <= new_row < rows and 0 <= new_col < columns:
                    array[new_row, new_col] = 0
    
    array [0,:]= wall
    array [:,0]= wall
    array [-1,:]= wall
    array [:,-1]= wall
    df = pd.DataFrame(array)
    if (npy_file):
        file = "Potential_Wells_" + str(number_of_loops) + "_" +str(timestamp) +".npy"
    else:
        file = "Potential_Wells_" + str(number_of_loops) + "_" +str(timestamp) +".npy"
    df.to_csv(file, index=False, header = False)
    number_of_loops += 1

number_of_loops = 1
while number_of_loops <= max_number_of_loops:
    generate()