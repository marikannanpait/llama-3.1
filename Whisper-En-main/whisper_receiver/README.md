## whisper_receiver
The whisper_receiver is a service designed to establish a connection with the appropriate server and proxy-pass traffic to port 8888.  
The service operates on port 7084, which is secured by an enabled firewall rule.  
The whisper_receiver.service has a symlink in the /etc/system/systemd directory.  

### Install steps
# 1. Remove any old Node installation
sudo apt remove -y nodejs npm

# 2. Add NodeSource repo for Node 22.x
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -

# 3. Install Node.js (this includes npm)
sudo apt install -y nodejs

# 4. Install packages
cd whisper_receiver/
npm ci  

## Start the service:  
Once the configurations are updated, you can start/restart the service:  
sudo systemctl restart whisper_receiver.service
