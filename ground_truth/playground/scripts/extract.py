# Copyright (c) 2024-2026 Sheng Hong <shenghong@xmu.edu.cn>
# SPDX-License-Identifier: BSD-3-Clause
"""extract.py <bag> <out.npz>: mocap poses, IMU and message timing of a bag (header stamps and receive times)."""
import sys, warnings, numpy as np; warnings.filterwarnings('ignore')
import rosbag
b = rosbag.Bag(sys.argv[1]); mo, im, ca, li = [], [], [], []
for t, m, r in b.read_messages(['/Robot_1/pose', '/livox/imu', '/left_camera/image', '/livox/lidar']):
    s, rt = m.header.stamp.to_sec(), r.to_sec()
    if t == '/Robot_1/pose': p, q = m.pose.position, m.pose.orientation; mo.append([s, rt, p.x, p.y, p.z, q.x, q.y, q.z, q.w])
    elif t == '/livox/imu': g, a = m.angular_velocity, m.linear_acceleration; im.append([s, rt, g.x, g.y, g.z, a.x, a.y, a.z])
    elif t == '/left_camera/image': ca.append([s, rt])
    else: li.append([s, rt])
np.savez(sys.argv[2], mocap=np.array(mo), imu=np.array(im), cam=np.array(ca), lidar=np.array(li))
