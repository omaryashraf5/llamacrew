# Running llamacrew Notebook on Mac with Remote Llama Stack Server

This guide shows how to run the Anthropic agent patterns notebook on your local Mac while connecting to the Llama Stack server on your dev machine.

---

## 🎯 **Prerequisites**

- ✅ Llama Stack server running on dev machine (port 5000)
- ✅ SSH access to dev machine
- ✅ Jupyter installed on your Mac
- ✅ llamacrew installed on your Mac

---

## 📋 **Setup Steps**

### **Step 1: Find Your Dev Machine's Hostname/IP**

On your dev machine, run:
```bash
# Get hostname
hostname

# Or get IP address
hostname -I | awk '{print $1}'
```

Example output: `devgpu005.rva2.facebook.com` or `172.16.1.100`

---

## 🔐 **Option 1: SSH Tunnel (Recommended)**

**Best for:** Security, works through firewalls

### **1.1 Create SSH Tunnel from Mac**

On your **local Mac**, open a terminal and run:

```bash
# Forward local port 5000 to dev machine's port 5000
ssh -L 5000:localhost:5000 omara@devgpu005.rva2.facebook.com -N
```

**Explanation:**
- `-L 5000:localhost:5000` = Forward local port 5000 to remote port 5000
- `-N` = Don't execute remote commands, just forward ports
- Leave this terminal open while using the notebook

### **1.2 Test the Connection**

On your Mac, verify the tunnel works:

```bash
# Should connect to remote Llama Stack
curl http://localhost:5000/v1/health
```

### **1.3 Download and Modify Notebook**

On your **Mac**, download the notebook:

```bash
# Copy notebook from dev machine to Mac
scp omara@devgpu005.rva2.facebook.com:/home/omara/Desktop/llamacrew/examples/anthropic_agent_patterns.ipynb ~/Downloads/

# Or use rsync
rsync -avz omara@devgpu005.rva2.facebook.com:/home/omara/Desktop/llamacrew/examples/ ~/llamacrew-examples/
```

### **1.4 Install llamacrew on Mac**

```bash
# On your Mac
pip install llama-stack-client

# If llamacrew is not published yet, copy the source
scp -r omara@devgpu005.rva2.facebook.com:/home/omara/Desktop/llamacrew ~/llamacrew
cd ~/llamacrew
pip install -e .
```

### **1.5 Modify Notebook Connection**

The notebook connection cell stays the same since tunnel maps to localhost:

```python
# This works because SSH tunnel maps localhost:5000 to remote
client = LlamaStackClient(base_url="http://localhost:5000")
```

### **1.6 Run the Notebook**

```bash
# On your Mac
cd ~/Downloads  # or ~/llamacrew-examples
jupyter notebook anthropic_agent_patterns.ipynb
```

**Advantages:**
- ✅ Secure (encrypted SSH tunnel)
- ✅ Works through firewalls
- ✅ No dev machine configuration changes needed
- ✅ Notebook code stays unchanged (localhost:5000)

---

## 🌐 **Option 2: Direct Connection**

**Best for:** Dev machine has public/accessible IP, no firewall restrictions

### **2.1 Check Llama Stack Server Binding**

On your **dev machine**, check if Llama Stack is bound to all interfaces:

```bash
# Check what ports are listening
netstat -tuln | grep 5000

# Should show 0.0.0.0:5000 (all interfaces) not 127.0.0.1:5000 (localhost only)
```

If it shows `127.0.0.1:5000`, restart Llama Stack to bind to all interfaces:

```bash
# On dev machine
llama-stack-server --host 0.0.0.0 --port 5000
```

### **2.2 Modify Notebook Connection URL**

Download the notebook to your Mac (see Option 1, Step 1.3), then **edit the connection cell**:

```python
# Change from:
client = LlamaStackClient(base_url="http://localhost:5000")

# To (use dev machine hostname/IP):
client = LlamaStackClient(base_url="http://devgpu005.rva2.facebook.com:5000")
# Or with IP:
# client = LlamaStackClient(base_url="http://172.16.1.100:5000")
```

### **2.3 Test Connection from Mac**

```bash
# On your Mac
curl http://devgpu005.rva2.facebook.com:5000/v1/health
```

### **2.4 Run the Notebook**

```bash
# On your Mac
jupyter notebook anthropic_agent_patterns.ipynb
```

**Advantages:**
- ✅ No SSH tunnel needed
- ✅ Simpler setup

**Disadvantages:**
- ❌ Less secure (unencrypted traffic)
- ❌ May not work through firewalls
- ❌ Requires dev machine configuration changes

---

## 🚀 **Quick Start (Recommended: SSH Tunnel)**

**On your Mac, run these commands:**

```bash
# Terminal 1: Create SSH tunnel (leave running)
ssh -L 5000:localhost:5000 omara@devgpu005.rva2.facebook.com -N

# Terminal 2: Copy notebook and run
scp omara@devgpu005.rva2.facebook.com:/home/omara/Desktop/llamacrew/examples/anthropic_agent_patterns.ipynb ~/Downloads/
cd ~/Downloads
jupyter notebook anthropic_agent_patterns.ipynb
```

That's it! The notebook will connect through the SSH tunnel to your dev machine's Llama Stack server.

---

## 🔍 **Troubleshooting**

### **Issue: "Connection refused" on localhost:5000**

**Cause:** SSH tunnel not running or failed

**Solution:**
```bash
# Check if tunnel is active
ps aux | grep "ssh -L 5000"

# Restart tunnel if needed
ssh -L 5000:localhost:5000 omara@devgpu005.rva2.facebook.com -N
```

---

### **Issue: "No route to host" with direct connection**

**Cause:** Firewall blocking port 5000

**Solution:** Use SSH tunnel (Option 1) instead

---

### **Issue: "llamacrew module not found"**

**Cause:** llamacrew not installed on Mac

**Solution:**
```bash
# Copy llamacrew source to Mac
scp -r omara@devgpu005.rva2.facebook.com:/home/omara/Desktop/llamacrew ~/llamacrew

# Install on Mac
cd ~/llamacrew
pip install -e .
```

---

### **Issue: Notebook kernel crashes**

**Cause:** Missing dependencies on Mac

**Solution:**
```bash
# Install all dependencies
pip install llama-stack-client jupyter ipykernel
```

---

## 📝 **Complete Example Session**

```bash
# ============================================
# Terminal 1: SSH Tunnel (keep running)
# ============================================
ssh -L 5000:localhost:5000 omara@devgpu005.rva2.facebook.com -N
# Leave this running...


# ============================================
# Terminal 2: Setup and Run
# ============================================

# Copy llamacrew to Mac
scp -r omara@devgpu005.rva2.facebook.com:/home/omara/Desktop/llamacrew ~/llamacrew

# Install llamacrew
cd ~/llamacrew
pip install -e .

# Copy notebook
cp examples/anthropic_agent_patterns.ipynb ~/Documents/

# Run Jupyter
cd ~/Documents
jupyter notebook anthropic_agent_patterns.ipynb

# In the notebook, connection works via tunnel:
# client = LlamaStackClient(base_url="http://localhost:5000")
```

---

## 🎉 **Success Checklist**

After setup, verify:

- [ ] SSH tunnel is running (Terminal 1)
- [ ] `curl http://localhost:5000/v1/health` returns success
- [ ] llamacrew installed on Mac (`pip list | grep llamacrew`)
- [ ] Jupyter can import llamacrew (`from llamacrew import Crew`)
- [ ] Notebook cells execute without connection errors

---

## 💡 **Pro Tips**

### **Persistent SSH Tunnel**

Add to `~/.ssh/config` on Mac:

```
Host llamastack-tunnel
    HostName devgpu005.rva2.facebook.com
    User omara
    LocalForward 5000 localhost:5000
    ServerAliveInterval 60
    ServerAliveCountMax 3
```

Then connect with:
```bash
ssh -N llamastack-tunnel
```

### **Auto-reconnect SSH Tunnel**

Use `autossh` for automatic reconnection:

```bash
# Install autossh (if not installed)
brew install autossh

# Auto-reconnecting tunnel
autossh -M 0 -L 5000:localhost:5000 omara@devgpu005.rva2.facebook.com -N
```

### **VS Code Remote Notebooks**

Alternative: Use VS Code Remote SSH to edit notebooks directly on dev machine:

1. Install "Remote - SSH" extension in VS Code
2. Connect to dev machine
3. Open notebook on dev machine directly
4. Runs on dev machine, edits locally in VS Code

---

## 🔗 **Additional Resources**

- **SSH Tunneling Guide:** `man ssh` (search for `-L`)
- **Llama Stack Docs:** https://llama-stack.readthedocs.io
- **Jupyter Notebooks:** https://jupyter.org/install

---

**Ready to run your notebook from Mac!** 🚀

Use SSH tunnel (Option 1) for the best security and compatibility.
