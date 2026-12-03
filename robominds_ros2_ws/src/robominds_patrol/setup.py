from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'robominds_patrol'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*.sdf')),
        (os.path.join('share', package_name, 'urdf'), glob('urdf/*.urdf')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Aaditya Sabharwal',
    maintainer_email='aaditya@tiet.edu',
    description='ROS 2 Humble + Ignition Gazebo acoustic anomaly patrol system',
    license='CC-BY-SA-4.0',
    entry_points={
        'console_scripts': [
            'acoustic_listener = robominds_patrol.acoustic_listener_node:main',
            'fault_classifier = robominds_patrol.fault_classifier_node:main',
            'patrol_coordinator = robominds_patrol.patrol_coordinator_node:main',
        ],
    },
)
