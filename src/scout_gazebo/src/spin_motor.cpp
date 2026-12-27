// ODE velocity motor on the bearing, independent of chassis commands.
#include <algorithm>
#include <cmath>
#include <memory>
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <ros/callback_queue.h>
#include <ros/ros.h>
#include <sensor_msgs/JointState.h>
#include <std_msgs/Float64.h>
#include <scout_gazebo/LidarAngle.h>

namespace gazebo {
class ScoutSpinMotor : public ModelPlugin {
 public:
  void Load(physics::ModelPtr model, sdf::ElementPtr sdf) override {
    joint_ = model->GetJoint("velodyne_spin_joint");
    if (!joint_ || !ros::isInitialized() || model->GetWorld()->Physics()->GetType() != "ode") {
      gzerr << "Scout spin motor requires ODE, gazebo_ros and velodyne_spin_joint.\n";
      return;
    }
    initial_ = limit(sdf->Get<double>("initial_speed"));
    node_.reset(new ros::NodeHandle());
    node_->setCallbackQueue(&queue_);
    sub_ = node_->subscribe("/velodyne_spin_joint_velocity_controller/command", 1,
                            &ScoutSpinMotor::command, this);
    states_ = node_->advertise<sensor_msgs::JointState>("/joint_states", 10);
    relative_ = node_->advertise<sensor_msgs::JointState>("/velodyne_relative_angle", 10);
    angles_ = node_->advertise<scout_gazebo::LidarAngle>("/velodyne_angle_deg", 10);
    Reset();
    update_ = event::Events::ConnectWorldUpdateBegin(
        [this](const common::UpdateInfo &info) { step(info.simTime); });
  }

  void Reset() override {
    if (!joint_) return;
    queue_.clear();
    last_ = published_ = common::Time::Zero;
    target_ = initial_;
    speed_ = 0;
    joint_->SetParam("fmax", 0, 1.0);
    joint_->SetParam("vel", 0, 0.0);
  }

 private:
  static double limit(double value) {
    return std::isfinite(value) ? std::max(-10.0, std::min(10.0, value)) : 0.0;
  }
  void command(const std_msgs::Float64::ConstPtr &msg) { target_ = limit(msg->data); }

  void step(const common::Time &now) {
    if (now < last_) Reset();
    const double dt = (now - last_).Double();
    last_ = now;
    if (dt <= 0.) return;
    queue_.callAvailable(ros::WallDuration(0));
    const double delta = 12.0 * std::min(dt, 0.01);
    speed_ += std::max(-delta, std::min(delta, target_ - speed_));
    joint_->SetParam("vel", 0, speed_);

    // Sample the measured joint, never the commanded speed or world-frame roll.
    if ((now - published_).Double() < 0.002) return;
    published_ = now;
    sensor_msgs::JointState state;
    state.header.stamp = ros::Time(now.sec, now.nsec);
    state.name = {joint_->GetName()};
    state.position = {joint_->Position(0)};
    state.velocity = {joint_->GetVelocity(0)};
    states_.publish(state);
    state.name[0] = "velodyne_relative_angle";
    double &angle = state.position[0];
    angle = std::fmod(angle, 2.0 * M_PI);
    if (angle < 0) angle += 2.0 * M_PI;
    relative_.publish(state);
    scout_gazebo::LidarAngle encoder;
    encoder.header = state.header;
    encoder.angle = angle * 180.0 / M_PI;
    angles_.publish(encoder);
  }

  double initial_ = 0., target_ = 0., speed_ = 0.;
  common::Time last_, published_;
  physics::JointPtr joint_;
  ros::CallbackQueue queue_;
  std::unique_ptr<ros::NodeHandle> node_;
  ros::Publisher states_, relative_, angles_;
  ros::Subscriber sub_;
  event::ConnectionPtr update_;
};
GZ_REGISTER_MODEL_PLUGIN(ScoutSpinMotor)
}  // namespace gazebo
