% Plot D-LI-Init state log (Log/Li_D_init_fastlio.txt)
clear;
close all;

data = load('../Log/Li_D_init_fastlio.txt');
t = data(:, 1) - data(1, 1);
vel = data(:, 2:4);
bg = data(:, 5:7);
grav = data(:, 8:10);
grav_norm = vecnorm(grav, 2, 2);

figure(1);

subplot(3, 1, 1);
plot(t, vel(:, 1), 'LineWidth', 1.3); hold on;
plot(t, vel(:, 2), 'LineWidth', 1.3);
plot(t, vel(:, 3), 'LineWidth', 1.3);
grid on;
ylabel('Velocity (m/s)');
title('D-LI-Init State Convergence');
legend('vx', 'vy', 'vz');

subplot(3, 1, 2);
plot(t, bg(:, 1), 'LineWidth', 1.3); hold on;
plot(t, bg(:, 2), 'LineWidth', 1.3);
plot(t, bg(:, 3), 'LineWidth', 1.3);
grid on;
ylabel('Gyro Bias (rad/s)');
legend('bg_x', 'bg_y', 'bg_z');

subplot(3, 1, 3);
plot(t, grav(:, 1), 'LineWidth', 1.3); hold on;
plot(t, grav(:, 2), 'LineWidth', 1.3);
plot(t, grav(:, 3), 'LineWidth', 1.3);
plot(t, grav_norm, 'k--', 'LineWidth', 1.2);
grid on;
xlabel('Relative Time (s)');
ylabel('Gravity (m/s^2)');
legend('g_x', 'g_y', 'g_z', '||g||');
