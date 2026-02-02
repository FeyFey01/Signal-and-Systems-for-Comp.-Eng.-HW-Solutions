# Rahim Yavuz Turan - 820220313
# Feyza Nur Keleş - 820220332

import numpy as np
import matplotlib.pyplot as plt
import control as ctr
import os


if not os.path.exists('q1plots'):
    os.makedirs('q1plots')

print("Starting CEN 354E Homework Question 1...")

# part 1a: pid control analysis
print("\n=== Part 1a: PID Control Analysis ===")

# given system transfer function hp(s) = 1/(s+2)^2 = 1/(s^2+4s+4)
Bbox = ctr.tf([1], [1, 4, 4])

# pid controller parameters to test
pid_params = [
    [0, 5, 0],    
    [5, 0, 5],    
    [5, 10, 0],   
    [5, 5, 1],    
    [5, 5, 10],   
    [20, 10, 5]   
]

# create pid controller transfer function
def create_pid_controller(Kp, Ki, Kd):

    num = [Kd, Kp, Ki]
    den = [1, 0]
    return ctr.tf(num, den)

# plot step responses for different pid parameters
plt.figure(figsize=(15, 10))
for i, (Kp, Ki, Kd) in enumerate(pid_params):
    plt.subplot(2, 3, i+1)
    controller_tf = create_pid_controller(Kp, Ki, Kd)
    sys_tf = ctr.feedback(ctr.series(controller_tf, Bbox))
    t, y = ctr.step_response(sys_tf)
    
    # plot step response and reference
    plt.plot(t, y, 'b-', linewidth=2, label='System Response')
    plt.plot(t, np.ones_like(t), 'r--', linewidth=1, label='Reference (Step)')
    plt.grid(True)
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.title(f'Plot {i+1}: Kp={Kp}, Ki={Ki}, Kd={Kd}')
    plt.legend()
    plt.xlim([0, max(t)])

plt.tight_layout()
plt.savefig('q1plots/part1a_step_responses.png', dpi=300, bbox_inches='tight')
plt.show()

# part 1b: noise analysis
print("\n=== Part 1b: Noise Analysis ===")

# use kp=10, ki=10, kd=10
Kp, Ki, Kd = 10, 10, 10
controller_tf = create_pid_controller(Kp, Ki, Kd)
sys_tf = ctr.feedback(ctr.series(controller_tf, Bbox))

# convert to scipy signal format for noise analysis
sys_scipy = sys_tf.returnScipySignalLTI()[0][0]
t_i = np.linspace(0, 20, 1000)
step_signal = np.ones(t_i.shape)
cos_signal = np.cos(t_i)
noise = np.random.normal(0, 0.5, t_i.shape)

def response_with_noise(sys_tf, t_i, ref, noise, title):
    """plot system response with and without noise"""
    plt.figure(figsize=(10, 6))
    t_out, y_clean = sys_tf.output(ref, t_i)[:2]
    plt.plot(t_out, y_clean, 'b-', linewidth=2, label='Without noise')
    t_out, y_noisy = sys_tf.output(ref + noise, t_i)[:2]
    plt.plot(t_out, y_noisy, 'r-', linewidth=1, label='With noise')    
    plt.xlabel('Time (s)')
    plt.ylabel('Output')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    return ref + noise

noisy_step = response_with_noise(sys_scipy, t_i, step_signal, noise, 'Step Response with Noise')
plt.savefig('q1plots/part1b_step_noise.png', dpi=300, bbox_inches='tight')
plt.show()

noisy_cos = response_with_noise(sys_scipy, t_i, cos_signal, noise, 'Cosine Response with Noise')
plt.savefig('q1plots/part1b_cos_noise.png', dpi=300, bbox_inches='tight')
plt.show()

# fft analysis of noisy step signal
fft_signal = np.fft.fftshift(np.fft.fft(noisy_step))
freqs = np.fft.fftshift(np.fft.fftfreq(len(noisy_step), t_i[1] - t_i[0]))

plt.figure(figsize=(12, 6))
plt.plot(freqs, np.abs(fft_signal))
plt.xlabel('Frequency (Hz)')
plt.ylabel('Magnitude')
plt.title('FFT of Step + Noise Signal')
plt.ylim(0, 100)
plt.grid(True)
plt.savefig('q1plots/part1b_fft_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

wc = 10  # cutoff frequency (rad/s)
filter_tf = ctr.tf([wc], [1, wc])  # first order low-pass filter
plt.figure(figsize=(12, 8))
ctr.bode_plot(filter_tf, dB=True)
plt.savefig('q1plots/part1b_filter_bode.png', dpi=300, bbox_inches='tight')
plt.show()

num_filtered = [Kp*wc, Kp*wc + Ki + Kd*wc, Ki*wc]
den_filtered = [1, wc, 0]
filtered_controller_tf = ctr.tf(num_filtered, den_filtered)

filtered_sys_tf = ctr.feedback(ctr.series(filtered_controller_tf, Bbox))
filtered_sys_scipy = filtered_sys_tf.returnScipySignalLTI()[0][0]

response_with_noise(filtered_sys_scipy, t_i, step_signal, noise, 'Filtered Step Response with Noise')
plt.savefig('q1plots/part1b_filtered_step_noise.png', dpi=300, bbox_inches='tight')
plt.show()

response_with_noise(filtered_sys_scipy, t_i, cos_signal, noise, 'Filtered Cosine Response with Noise')
plt.savefig('q1plots/part1b_filtered_cos_noise.png', dpi=300, bbox_inches='tight')
plt.show()


bbox_unstable = ctr.tf([1], [1, 0, -4])

poles = ctr.poles(bbox_unstable)
try:
    t, y = ctr.step_response(bbox_unstable)
    plt.figure(figsize=(10, 6))
    plt.plot(t, y)
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.title('Step Response of Unstable System')
    plt.grid(True)
    plt.savefig('q1plots/part1c_unstable_step.png', dpi=300, bbox_inches='tight')
    plt.show()
except:
    print("System too unstable to plot step response")

# root locus for proportional control only
if 'ggplot' in plt.style.available:
    plt.style.use('ggplot')

plt.figure(figsize=(10, 8))
p_locus, gains = ctr.root_locus(bbox_unstable, plot=True, grid=True)
plt.title('Root Locus for Proportional Control')
plt.savefig('q1plots/part1c_root_locus_proportional.png', dpi=300, bbox_inches='tight')
plt.show()

# new controller hc(s) = k*(s-β)/(s-α) where α=-1, β=-2, k=1
alpha = -1
beta = -2
K = 1
new_controller = ctr.tf([K, -K*beta], [1, -alpha])
print(f"New controller: Hc(s) = {K}*(s{-beta})/(s{-alpha})")

# combined system for root locus
combined_sys = ctr.series(new_controller, bbox_unstable)

plt.figure(figsize=(10, 8))
p_locus_new, gains_new = ctr.root_locus(combined_sys, plot=True, grid=True)
plt.title('Root Locus with Lead Compensator')
plt.savefig('q1plots/part1c_root_locus_compensator.png', dpi=300, bbox_inches='tight')
plt.show()

# find stable gain
error_real_part_th = -0.5
stable_gain = None
stable_poles = None

for i, (poles_row, gain) in enumerate(zip(p_locus_new, gains_new)):
    # check if all poles have real parts less than threshold
    if np.all(np.real(poles_row) < error_real_part_th):
        stable_gain = gain
        stable_poles = poles_row
        print(f"Found stable gain K = {stable_gain:.3f}")
        print(f"Corresponding poles: {stable_poles}")
        break
    
#we cannot find any
if stable_gain is not None:

    stabilized_controller = ctr.tf([stable_gain, -stable_gain*beta], [1, -alpha])
    stabilized_system = ctr.feedback(ctr.series(stabilized_controller, bbox_unstable))
    
    # plot step response of stabilized system
    t, y = ctr.step_response(stabilized_system)
    plt.figure(figsize=(10, 6))
    plt.plot(t, y, 'b-', linewidth=2, label='Stabilized System')
    plt.plot(t, np.ones_like(t), 'r--', linewidth=1, label='Reference')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.title(f'Step Response of Stabilized System (K={stable_gain:.3f})')
    plt.legend()
    plt.grid(True)
    plt.savefig('q1plots/part1c_stabilized_step.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("System successfully stabilized!")
else:
    print("Could not find stable gain")

