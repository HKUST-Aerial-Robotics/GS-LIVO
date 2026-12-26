/*
 * Copyright (c) 2024-2026 Sheng Hong <shenghong@xmu.edu.cn>
 *
 * This file is part of GS-LIVO.
 * Licensed under the GNU General Public License v2.0 (see LICENSE).
 */

#include "gs_livo.h"

int main(int argc, char **argv)
{
  ros::init(argc, argv, "gs_livo");
  ros::NodeHandle nh;
  image_transport::ImageTransport it(nh);
  GsLivo node(nh);
  node.initializeSubscribersAndPublishers(nh, it);
  node.run();
  return 0;
}
