from glob import glob

from setuptools import setup


package_name = 'rosbot_pick_place'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ubuntu',
    maintainer_email='JetAuto@example.com',
    description='Photograph, upload, and move an object with the robot arm.',
    license='NOASSERTION',
    entry_points={
        'console_scripts': [
            'pick_place = rosbot_pick_place.pick_place:main',
        ],
    },
)
