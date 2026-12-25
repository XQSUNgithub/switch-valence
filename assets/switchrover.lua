do
local V=Vector3.new
local origin=V(-7,0,8)
local function part(n,s,pos,fixed,density,mu,col)
 local a=Instance.new("Part")
 a.Name=n;a.Size=s;a.Position=origin+pos;a.Anchored=fixed;a.Color=col
 a.CustomPhysicalProperties=PhysicalProperties.new(density,mu,0.02,1,1)
 a.Parent=Workspace
 return a
end
local teal=Color3.fromRGB(21,151,151)
local orange=Color3.fromRGB(255,140,40)
local chassis=part("Rover",V(1.4,.45,1.1),V(0,.28,0),false,3,0.01,teal)
local body={chassis}
local function add(n,s,pos,c)
 local b=part(n,s,pos,false,.6,.02,c)
 local w=Instance.new("WeldConstraint");w.Part0=chassis;w.Part1=b;w.Parent=chassis
 table.insert(body,b)
 return b
end
add("L",V(.58,.38,.22),V(-.36,.255,-.66),orange)
add("R",V(.58,.38,.22),V(.36,.255,-.66),orange)
add("A",V(.04,.35,1.05),V(-.71,.25,0),teal)
add("B",V(.04,.35,1.05),V(.71,.25,0),teal)
add("K",V(1.38,.36,.04),V(0,.25,.56),teal)
add("S",V(1.28,.055,1),V(0,.032,0),teal)
local hits={}
local counter=0
for _,b in ipairs(body) do
 local id=b.Name
 hits[id]={}
 b.Touched:Connect(function(o)
  hits[id][o.Name]=true
  print("HIT "..counter.." "..id.." "..o.Name)
 end)
 b.TouchEnded:Connect(function(o)
  hits[id][o.Name]=nil
  print("OFF "..counter.." "..id.." "..o.Name)
 end)
end
local colors={Color3.fromRGB(223,66,64),Color3.fromRGB(245,193,45),Color3.fromRGB(53,123,234),Color3.fromRGB(177,91,223)}
local boxes={}
for i,v in ipairs(layout) do
 local a=part("Box"..i,V(.91,.91,.91),V(v[1],.46,-v[2]),v[3]==0,v[3]==0 and 5 or v[3],.35,colors[v[4] or i])
 table.insert(boxes,a)
end
local lamps={}
local count={}
local last={}
local hues={}
local function press(i)
 if counter-(last[i] or -100)<40 then return end
 last[i]=counter
 count[i]=(count[i] or 0)+1
 local k=layout[i][5]
 local high=(k==1 or k==3 or (k==2 and count[i]%2==1) or (k==4 and coin[count[i]]==1))
 local h=high and 1.8 or .62
 local p=lamps[i].Position
 lamps[i].Position=V(p.X,h,p.Z)
 hues[i]=(k==3) and (count[i]%4+1) or 5
 lamps[i].Color=colors[hues[i]] or Color3.fromRGB(35,204,170)
 print("PRESS "..counter.." "..i.." "..count[i].." "..h.." "..hues[i])
end
for i,v in ipairs(layout) do
 local index=i
 hues[i]=5
 lamps[i]=part("Indicator"..i,V(.6,.6,.6),V(v[1],1.18,-v[2]-.65),true,1,.5,Color3.fromRGB(35,204,170))
 boxes[i].Touched:Connect(function(o)
  if o.Name=="L" or o.Name=="R" then press(index) end
 end)
end

local mode="idle"
local duration=0
local seq=0
local ttl=0
local yaw=0
local from=V(0,0,0)
local dest=0
local dir=V(0,0,0)
local fmt="%.4f %.4f %.4f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f"
local function poses()
 local vals={}
 for _,b in ipairs(body) do table.insert(vals,string.format(fmt,b.CFrame:GetComponents())) end
 for _,b in ipairs(boxes) do table.insert(vals,string.format(fmt,b.CFrame:GetComponents())) end
 for _,b in ipairs(lamps) do table.insert(vals,string.format(fmt,b.CFrame:GetComponents())) end
 local contact=""
 for _,b in ipairs(body) do if next(hits[b.Name])~=nil then contact=contact..b.Name end end
 print("POSE "..seq.." "..counter.." "..mode.." "..(contact=="" and "-" or contact).." "..table.concat(vals," "))
end
AgentInputService.InputReceived:Connect(function(player,kind,d)
 if kind~="Drive" then return end
 seq=d.seq;mode=d.move;duration=math.floor(d.ticks);ttl=duration+24
 from=chassis.Position
 local right=V(math.cos(yaw),0,-math.sin(yaw))
 local look=V(-math.sin(yaw),0,-math.cos(yaw))
 dir=V(0,0,0)
 if mode=="F" then dir=look elseif mode=="B" then dir=-look elseif mode=="L" then dir=-right elseif mode=="R" then dir=right end
 if mode=="J" then yaw=yaw+math.rad(d.amount) elseif mode=="K" then yaw=yaw-math.rad(d.amount) end
 dest=d.amount
 print("BEGIN "..seq)
 poses()
end)
RunService.Heartbeat:Connect(function(dt)
 counter=counter+1
 local _,angle=chassis.CFrame:ToOrientation()
 local v=chassis.AssemblyLinearVelocity
 local target=V(0,0,0)
 if ttl>24 and dir.Magnitude>.1 then
  local remaining=dest-(chassis.Position-from):Dot(dir)
  target=dir*math.clamp(remaining*12,0,2.5)
 end
 local delta=target-V(v.X,0,v.Z)
 if delta.Magnitude>.25 then delta=delta.Unit*.25 end
 chassis:ApplyImpulse(delta*chassis:GetMass())
 local yerr=math.atan2(math.sin(yaw-angle),math.cos(yaw-angle))
 local up=chassis.CFrame.UpVector
 chassis.AssemblyAngularVelocity=V(up.Z*-12,math.clamp(yerr*13,-2,2),up.X*12)
 if ttl>0 then
  ttl=ttl-1
  if ttl%3==0 then poses() end
  if ttl==0 then print("DONE "..seq) end
 end
end)
end
