import numpy as np
import matplotlib.pyplot as plt

### Parameters ###
# fixed
g = 9.81 # gravity

# surface-shoe coefficient of friction
mu = 1.0 # based on surface mostly (clay = 0.5-0.7, hard = 0.8-1.2, grass = )

# player specific
height = 1.86 # height of player (m)
mass = 70.3 # mass of player (kg)

# anthropometric data (estimated)
len_foot = 0.152 * height # estimated length of foot (m)
len_shank = 0.246 * height # estimated length of shank (m)
len_thigh = 0.245 * height # estimated length of thigh (m)
len_trunk_head_arms = 0.520 * height # estimated length of trunk and head (m)
mass_foot = 0.0145 * mass # estimated mass of foot (kg)
mass_shank = 0.0535 * mass # estimated mass of shank (kg)
mass_thigh = 0.100 * mass # estimated mass of thigh (kg)
mass_trunk_head_arms = 0.678 * mass # estimated mass of trunk and head and arms (kg)

# center of mass fraction estimates
com_foot_frac = 0.50 # from ankle joint
com_shank_frac = 0.433 # from knee joint
com_thigh_frac = 0.433 # from hip joint
com_trunk_head_arms_frac = 0.626 # from hip joint

# posture angles with respect to vertical (y-axis)
theta_shank = np.deg2rad(-40) # shank points neg x and pos y
theta_thigh = np.deg2rad(-55) # thigh points neg x and pos y
theta_trunk_head_arms = np.deg2rad(-15) # trunk, head, arms points pos x and pos y


### Functions ###
def compute_joint_positions(len_shank, len_thigh, len_trunk_head_arms,
                            theta_shank, theta_thigh, theta_trunk_head_arms):
    ankle_pos = np.array([0.0, 0.0]) # ankle fixed at origin
    knee_pos = ankle_pos + np.array([len_shank * np.sin(theta_shank), len_shank * np.cos(theta_shank)]) # position of knee joint
    hip_pos = knee_pos + np.array([len_thigh * np.sin(theta_thigh), len_thigh * np.cos(theta_thigh)]) # position of hip joint
    head_pos = hip_pos + np.array([len_trunk_head_arms * np.sin(theta_trunk_head_arms), len_trunk_head_arms * np.cos(theta_trunk_head_arms)]) # position of top of head joint
    return ankle_pos, knee_pos, hip_pos, head_pos


def compute_knee_moment(mu,
                        len_shank, len_thigh, len_trunk_head_arms,
                        theta_shank, theta_thigh, theta_trunk_head_arms,
                        com_foot_frac, com_shank_frac, com_thigh_frac, com_trunk_head_arms_frac):
    ankle_pos, knee_pos, hip_pos, head_pos = compute_joint_positions(len_shank, len_thigh, len_trunk_head_arms, theta_shank, theta_thigh, theta_trunk_head_arms) # computes position of joints
    foot_com_pos = ankle_pos + np.array([com_foot_frac * len_foot, 0.0]) # foot assumed to always point pos x only
    shank_com_pos = knee_pos - np.array([com_shank_frac * (len_shank * np.sin(theta_shank)), com_shank_frac * (len_shank * np.cos(theta_shank))]) # COM frac from ankle so translate pos x and neg y
    thigh_com_pos = hip_pos - np.array([com_thigh_frac * (len_thigh * np.sin(theta_thigh)), com_thigh_frac * (len_thigh * np.cos(theta_thigh))]) # COM frac from hip so translate pos x and neg y
    trunk_head_arms_com_pos = hip_pos + np.array([com_trunk_head_arms_frac * (len_trunk_head_arms * np.sin(theta_trunk_head_arms)), com_trunk_head_arms_frac * (len_trunk_head_arms * np.cos(theta_trunk_head_arms))]) # COM frac from hip so translate pos x and pos y

    external_forces = [] # list to store all known external forces
    coordinates = [] # list to store all coordinates/points where external forces act

    normal_force = mass * g # calculate normal force from y-direction force balance equation (normal_force - total_weight = 0)
    friction_force = mu * normal_force # calculate friction force
    ground_rxn_force = np.array([-friction_force, normal_force]) # form ground reaction force (friction force in neg x direction opposing sliding direction)
    external_forces.append(ground_rxn_force) # append ground reaction force
    coordinates.append(ankle_pos) # append ankle position (because assume ground reaction force acts at ankle)

    for mass_limb, com_pos in [(mass_foot, foot_com_pos),
                           (mass_shank, shank_com_pos),
                           (mass_thigh, thigh_com_pos),
                           (mass_trunk_head_arms, trunk_head_arms_com_pos)]:
        external_forces.append(np.array([0.0, -mass_limb * g])) # append weight vector for each limb/segment
        coordinates.append(com_pos) # append coordinate/point where weight acts

    external_knee_moment = 0.0
    knee_pos_x, knee_pos_y = knee_pos # decompose knee joint pos to x and y components
    for external_force, coordinate in zip(external_forces, coordinates):
        external_force_x, external_force_y = external_force # decompose external force to x and y components
        coordinate_x, coordinate_y = coordinate # decompose coordinate where external force acting to x and y components
        r_x, r_y = coordinate_x - knee_pos_x, coordinate_y - knee_pos_y # calculate x and y component moment arms
        external_knee_moment += r_x * external_force_y - r_y * external_force_x # calculate external moment felt at knee joint
    
    internal_knee_moment = -external_knee_moment # internal knee moment must equal neg of external_knee_moment for quasi-static equilibrium
    return internal_knee_moment
    

def plot_diagram(len_shank, len_thigh, len_trunk_head_arms,
                 theta_shank, theta_thigh, theta_trunk_head_arms,
                 com_foot_frac, com_shank_frac, com_thigh_frac, com_trunk_head_arms_frac):
    ankle_pos, knee_pos, hip_pos, head_pos = compute_joint_positions(len_shank, len_thigh, len_trunk_head_arms, theta_shank, theta_thigh, theta_trunk_head_arms) # computes position of joints
    toe_pos = ankle_pos + np.array([len_foot, 0.0]) # toe is pos x with respect to ankle
    foot_com_pos = ankle_pos + np.array([com_foot_frac * len_foot, 0.0]) # foot assumed to always point pos x only
    shank_com_pos = knee_pos - np.array([com_shank_frac * (len_shank * np.sin(theta_shank)), com_shank_frac * (len_shank * np.cos(theta_shank))]) # COM frac from ankle so translate pos x and neg y
    thigh_com_pos = hip_pos - np.array([com_thigh_frac * (len_thigh * np.sin(theta_thigh)), com_thigh_frac * (len_thigh * np.cos(theta_thigh))]) # COM frac from hip so translate pos x and neg y
    trunk_head_arms_com_pos = hip_pos + np.array([com_trunk_head_arms_frac * (len_trunk_head_arms * np.sin(theta_trunk_head_arms)), com_trunk_head_arms_frac * (len_trunk_head_arms * np.cos(theta_trunk_head_arms))]) # COM frac from hip so translate pos x and pos y

    fig, ax = plt.subplots(figsize = (5,7))
    ax.plot([ankle_pos[0], toe_pos[0]], [ankle_pos[1], toe_pos[1]], color = 'red', linewidth = 3, label = 'Foot') # draw foot segment
    ax.plot([ankle_pos[0], knee_pos[0]], [ankle_pos[1], knee_pos[1]], color = 'orange', linewidth = 3, label = 'Shank') # draw shank segment
    ax.plot([knee_pos[0], hip_pos[0]], [knee_pos[1], hip_pos[1]], color = 'green', linewidth = 3, label = 'Thigh') # draw knee segment
    ax.plot([hip_pos[0], head_pos[0]], [hip_pos[1], head_pos[1]], color = 'blue', linewidth = 3, label = 'Trunk') # draw trunk, head, arms segment
    ax.scatter(ankle_pos[0], ankle_pos[1], color = 'red', s = 50, label = "Ankle Joint") # plot dot for ankle joint
    ax.scatter(knee_pos[0], knee_pos[1], color = 'orange', s = 50, label = "Knee Joint") # plot dot for knee joint
    ax.scatter(hip_pos[0], hip_pos[1], color = 'green', s = 50, label = "Hip Joint") # plot dot for hip joint
    ax.scatter(head_pos[0], head_pos[1], color = 'blue', s = 50, label = "Top of Head") # plot dot for top of head
    ax.scatter([foot_com_pos[0], shank_com_pos[0], thigh_com_pos[0], trunk_head_arms_com_pos[0]], # plot dots for COMs
               [foot_com_pos[1], shank_com_pos[1], thigh_com_pos[1], trunk_head_arms_com_pos[1]],
               color = 'black', s = 50, label = "Center of Mass")
    ax.set_title("2D Posture Diagram of Forward Sliding Player") # set title
    ax.set_xlabel("x-axis (right)") # set x-axis label
    ax.set_ylabel("y-axis (up)") #  set y-axis label
    ax.grid(True) # add grid
    ax.legend(loc="upper right") # add legend
    ax.set_xlim(hip_pos[0]-0.25, toe_pos[0]+0.25) # set x-axis limits
    ax.set_ylim(ankle_pos[1]-0.25, head_pos[1]+0.25) # set y-axis limits

    plt.show()


### Main Script ###
print("Internal Knee Joint Momemnt:", compute_knee_moment(mu,
                                                    len_shank, len_thigh, len_trunk_head_arms,
                                                    theta_shank, theta_thigh, theta_trunk_head_arms,
                                                    com_foot_frac, com_shank_frac, com_thigh_frac, com_trunk_head_arms_frac))
plot_diagram(len_shank, len_thigh, len_trunk_head_arms,
                 theta_shank, theta_thigh, theta_trunk_head_arms,
                 com_foot_frac, com_shank_frac, com_thigh_frac, com_trunk_head_arms_frac)
