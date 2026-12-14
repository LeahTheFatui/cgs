#include "application.hpp"

#include <imgui.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <vector>
#include <string>
#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace application { namespace {
constexpr float PI = 3.14159265358979323846f;
constexpr uint32_t MAX_POINTS = 16, MAX_SPOTS = 16, MAX_DRAWS = 2 + MAX_POINTS + MAX_SPOTS;
constexpr uint32_t MATERIAL_COUNT = 3;

struct Vec3 { float x,y,z; };
struct Vec4 { float x,y,z,w; };
struct Mat4 { float m[16]{}; };

Mat4 identity(){ Mat4 r{}; r.m[0]=r.m[5]=r.m[10]=r.m[15]=1; return r; }
Mat4 mul(const Mat4&a,const Mat4&b){ Mat4 r{}; for(int c=0;c<4;c++)for(int y=0;y<4;y++)for(int k=0;k<4;k++)r.m[c*4+y]+=a.m[k*4+y]*b.m[c*4+k]; return r; }
Mat4 tr(float x,float y,float z){ Mat4 r=identity();r.m[12]=x;r.m[13]=y;r.m[14]=z;return r; }
Mat4 sc(float x,float y,float z){ Mat4 r=identity();r.m[0]=x;r.m[5]=y;r.m[10]=z;return r; }
Mat4 rx(float a){Mat4 r=identity();float c=cosf(a),s=sinf(a);r.m[5]=c;r.m[9]=-s;r.m[6]=s;r.m[10]=c;return r;}
Mat4 ry(float a){Mat4 r=identity();float c=cosf(a),s=sinf(a);r.m[0]=c;r.m[8]=s;r.m[2]=-s;r.m[10]=c;return r;}
Mat4 rz(float a){Mat4 r=identity();float c=cosf(a),s=sinf(a);r.m[0]=c;r.m[4]=-s;r.m[1]=s;r.m[5]=c;return r;}
Mat4 perspective(float f,float a,float n,float z){Mat4 r{};float q=1/tanf(f*.5f);r.m[0]=q/a;r.m[5]=-q;r.m[10]=z/(n-z);r.m[11]=-1;r.m[14]=z*n/(n-z);return r;}
Mat4 ortho(float extent,float nearZ,float farZ){
    Mat4 r=identity(); r.m[0]=1.0f/extent; r.m[5]=-1.0f/extent;
    r.m[10]=1.0f/(nearZ-farZ); r.m[14]=nearZ/(nearZ-farZ); return r;
}
Vec3 norm(Vec3 v){float l=sqrtf(v.x*v.x+v.y*v.y+v.z*v.z);if(l<1e-6f)return {0,0,-1};return {v.x/l,v.y/l,v.z/l};}
Mat4 lookAt(Vec3 e,Vec3 c,Vec3 up){Vec3 f=norm({c.x-e.x,c.y-e.y,c.z-e.z});Vec3 s=norm({f.y*up.z-f.z*up.y,f.z*up.x-f.x*up.z,f.x*up.y-f.y*up.x});Vec3 u={s.y*f.z-s.z*f.y,s.z*f.x-s.x*f.z,s.x*f.y-s.y*f.x};Mat4 r=identity();r.m[0]=s.x;r.m[4]=s.y;r.m[8]=s.z;r.m[1]=u.x;r.m[5]=u.y;r.m[9]=u.z;r.m[2]=-f.x;r.m[6]=-f.y;r.m[10]=-f.z;r.m[12]=-(s.x*e.x+s.y*e.y+s.z*e.z);r.m[13]=-(u.x*e.x+u.y*e.y+u.z*e.z);r.m[14]=f.x*e.x+f.y*e.y+f.z*e.z;return r;}

struct Vertex { float pos[3], color[3], normal[3], uv[2]; };
struct alignas(16) SceneUbo { Mat4 viewProj,lightViewProj; Vec4 camera,ambient,dirDirection,dirColor,counts; };
struct alignas(16) ModelUbo { Mat4 model; Vec4 albedo,specular,params; };
struct alignas(16) GpuLight { Vec4 position,color; };
struct alignas(16) GpuSpot { Vec4 position,direction,color,cone; };
struct Light { Vec3 pos; float color[3]; float intensity=12; };
struct Spot { Vec3 pos,dir; float color[3]; float intensity=18,inner=15,outer=25; };
struct Object { Vec3 pos{0,0,0},rot{0,0,0},size{1,1,1}; float tint[3]{1,1,1}; float spec[3]{1,1,1}; float shininess=48; };
struct Buffer { VkBuffer handle=VK_NULL_HANDLE; VmaAllocation allocation=VK_NULL_HANDLE; void* mapped=nullptr; };
struct Texture { VkImage image=VK_NULL_HANDLE; VmaAllocation allocation=VK_NULL_HANDLE; VkImageView view=VK_NULL_HANDLE; };
struct Renderer {
    VkPipeline pipeline=VK_NULL_HANDLE, shadowPipeline=VK_NULL_HANDLE; VkPipelineLayout layout=VK_NULL_HANDLE;
    VkDescriptorSetLayout sceneLayout=VK_NULL_HANDLE, materialLayout=VK_NULL_HANDLE;
    VkDescriptorPool pool=VK_NULL_HANDLE; VkDescriptorSet sceneSet=VK_NULL_HANDLE;
    Buffer scene,points,spots,models,vertex,index;
    VkDescriptorSet materialSets[MATERIAL_COUNT]{};
    Texture albedo[MATERIAL_COUNT],specular,emissive;
    VkSampler sampler=VK_NULL_HANDLE, shadowSampler=VK_NULL_HANDLE;
    Texture shadowMap; VkFormat shadowFormat=VK_FORMAT_D32_SFLOAT;
    uint32_t cubeIndexCount=36, floorFirstIndex=36;
    VkDeviceSize modelStride=0; uint32_t indexCount=0; bool ready=false;
} g;

Object object;
std::vector<Light> pointLights{{{1.8f,1.6f,2.0f},{1.0f,.78f,.55f},24}};
std::vector<Spot> spotLights;
Vec3 cameraPos{0,0,5.5f}; float yaw=-PI*.5f,pitch=0,fov=55,ambient=.16f;
float dir[3]{-.4f,-1,-.3f},dirColor[3]{.75f,.78f,.85f},clearColor[4]{.055f,.065f,.085f,1};
bool showPointViz=true,showSpotViz=true,animate=false,fancySampling=true;
int selectedMaterial=0; double previousTime=0; float animationTime=0;
float shadowArea=8.0f, depthBias=0.0015f;

bool check(VkResult r,const char* what){if(r==VK_SUCCESS)return true;std::cerr<<what<<" failed: "<<int(r)<<'\n';return false;}

bool createBuffer(VkDeviceSize size,VkBufferUsageFlags usage,VmaMemoryUsage memoryUsage,Buffer& out,bool mapped=false){
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};bi.size=size;bi.usage=usage;bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo ai{};ai.usage=memoryUsage;
    if(mapped) ai.flags=VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT|VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo info{};
    if(vmaCreateBuffer(graphics::internal::context.allocator,&bi,&ai,&out.handle,&out.allocation,&info)!=VK_SUCCESS)return false;
    out.mapped=info.pMappedData;return true;
}
void destroyBuffer(Buffer& b){if(b.handle)vmaDestroyBuffer(graphics::internal::context.allocator,b.handle,b.allocation);b={};}

bool immediate(const std::function<void(VkCommandBuffer)>& record){
    auto& c=graphics::internal::context;
    VkCommandPool pool=VK_NULL_HANDLE;VkCommandBuffer cmd=VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};pci.queueFamilyIndex=c.graphics_queue_index;
    if(!check(vkCreateCommandPool(c.device,&pci,nullptr,&pool),"temporary command pool"))return false;
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ai.commandPool=pool;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=1;
    if(!check(vkAllocateCommandBuffers(c.device,&ai,&cmd),"temporary command buffer")){vkDestroyCommandPool(c.device,pool,nullptr);return false;}
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    bool ok=check(vkBeginCommandBuffer(cmd,&bi),"begin upload command");
    if(ok){record(cmd);ok=check(vkEndCommandBuffer(cmd),"end upload command");}
    if(ok){VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&cmd;ok=check(vkQueueSubmit(c.graphics_queue,1,&si,VK_NULL_HANDLE),"submit upload")&&check(vkQueueWaitIdle(c.graphics_queue),"wait upload");}
    vkDestroyCommandPool(c.device,pool,nullptr);return ok;
}
bool uploadBuffer(const void* data,VkDeviceSize size,VkBufferUsageFlags usage,Buffer& dst){
    Buffer staging;
    if(!createBuffer(size,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,VMA_MEMORY_USAGE_AUTO,staging,true))return false;
    std::memcpy(staging.mapped,data,size);
    if(!createBuffer(size,usage|VK_BUFFER_USAGE_TRANSFER_DST_BIT,VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,dst,false)){destroyBuffer(staging);return false;}
    bool ok=immediate([&](VkCommandBuffer cmd){VkBufferCopy copy{0,0,size};vkCmdCopyBuffer(cmd,staging.handle,dst.handle,1,&copy);});
    destroyBuffer(staging);return ok;
}
bool transitionImage(VkImage image,VkImageLayout oldLayout,VkImageLayout newLayout){
    return immediate([&](VkCommandBuffer cmd){
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};b.oldLayout=oldLayout;b.newLayout=newLayout;
        b.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;b.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;b.image=image;
        b.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
        VkPipelineStageFlags src=VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,dst=VK_PIPELINE_STAGE_TRANSFER_BIT;
        if(oldLayout==VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL){b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;src=VK_PIPELINE_STAGE_TRANSFER_BIT;dst=VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;}
        else {b.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;}
        vkCmdPipelineBarrier(cmd,src,dst,0,0,nullptr,0,nullptr,1,&b);
    });
}
bool loadTexture(const char* path,Texture& tex){
    int w=0,h=0,channels=0;stbi_uc* pixels=stbi_load(path,&w,&h,&channels,4);
    if(!pixels){std::cerr<<"Cannot load texture: "<<path<<" ("<<stbi_failure_reason()<<")\n";return false;}
    VkDeviceSize size=VkDeviceSize(w)*VkDeviceSize(h)*4;Buffer staging;
    if(!createBuffer(size,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,VMA_MEMORY_USAGE_AUTO,staging,true)){stbi_image_free(pixels);return false;}
    std::memcpy(staging.mapped,pixels,size);vmaFlushAllocation(graphics::internal::context.allocator,staging.allocation,0,size);stbi_image_free(pixels);
    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};ii.imageType=VK_IMAGE_TYPE_2D;ii.format=VK_FORMAT_R8G8B8A8_UNORM;
    ii.extent={uint32_t(w),uint32_t(h),1};ii.mipLevels=1;ii.arrayLayers=1;ii.samples=VK_SAMPLE_COUNT_1_BIT;ii.tiling=VK_IMAGE_TILING_OPTIMAL;
    ii.usage=VK_IMAGE_USAGE_TRANSFER_DST_BIT|VK_IMAGE_USAGE_SAMPLED_BIT;ii.sharingMode=VK_SHARING_MODE_EXCLUSIVE;ii.initialLayout=VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo ac{};ac.usage=VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if(vmaCreateImage(graphics::internal::context.allocator,&ii,&ac,&tex.image,&tex.allocation,nullptr)!=VK_SUCCESS){destroyBuffer(staging);return false;}
    bool ok=transitionImage(tex.image,VK_IMAGE_LAYOUT_UNDEFINED,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    if(ok)ok=immediate([&](VkCommandBuffer cmd){VkBufferImageCopy cp{};cp.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};cp.imageExtent={uint32_t(w),uint32_t(h),1};vkCmdCopyBufferToImage(cmd,staging.handle,tex.image,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,1,&cp);});
    if(ok)ok=transitionImage(tex.image,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    destroyBuffer(staging);
    if(!ok)return false;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};vi.image=tex.image;vi.viewType=VK_IMAGE_VIEW_TYPE_2D;vi.format=VK_FORMAT_R8G8B8A8_UNORM;vi.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
    return check(vkCreateImageView(graphics::internal::context.device,&vi,nullptr,&tex.view),"texture image view");
}
void destroyTexture(Texture& t){auto& c=graphics::internal::context;if(t.view)vkDestroyImageView(c.device,t.view,nullptr);if(t.image)vmaDestroyImage(c.allocator,t.image,t.allocation);t={};}

struct MeshData { std::vector<Vertex> vertices; std::vector<uint32_t> indices; };
MeshData makeCube(){
    const Vec3 p[8]={{-.5f,-.5f,-.5f},{.5f,-.5f,-.5f},{.5f,.5f,-.5f},{-.5f,.5f,-.5f},{-.5f,-.5f,.5f},{.5f,-.5f,.5f},{.5f,.5f,.5f},{-.5f,.5f,.5f}};
    const int faces[6][4]={{0,3,2,1},{4,5,6,7},{0,4,7,3},{1,2,6,5},{0,1,5,4},{3,7,6,2}};
    const Vec3 ns[6]={{0,0,-1},{0,0,1},{-1,0,0},{1,0,0},{0,-1,0},{0,1,0}};
    const float uv[4][2]={{0,0},{1,0},{1,1},{0,1}};
    MeshData m;
    for(int f=0;f<6;f++){
        for(int j=0;j<4;j++){auto q=p[faces[f][j]];m.vertices.push_back({{q.x,q.y,q.z},{1,1,1},{ns[f].x,ns[f].y,ns[f].z},{uv[j][0],uv[j][1]}});}
        uint32_t b=uint32_t(f*4);m.indices.insert(m.indices.end(),{b,b+1,b+2,b,b+2,b+3});
    }
    // A large horizontal floor, appended after the cube indices.
    const uint32_t base = uint32_t(m.vertices.size());
    m.vertices.push_back({{-8.0f,-1.0f,-8.0f},{1,1,1},{0,1,0},{0,0}});
    m.vertices.push_back({{ 8.0f,-1.0f,-8.0f},{1,1,1},{0,1,0},{8,0}});
    m.vertices.push_back({{ 8.0f,-1.0f, 8.0f},{1,1,1},{0,1,0},{8,8}});
    m.vertices.push_back({{-8.0f,-1.0f, 8.0f},{1,1,1},{0,1,0},{0,8}});
    m.indices.insert(m.indices.end(),{base,base+2,base+1,base,base+3,base+2});
    return m;
}
Mat4 modelMatrix(const Object&o){return mul(tr(o.pos.x,o.pos.y,o.pos.z),mul(rz(o.rot.z),mul(ry(o.rot.y),mul(rx(o.rot.x),sc(o.size.x,o.size.y,o.size.z)))));}

bool createDescriptors(){
    auto& c=graphics::internal::context;
    VkDescriptorSetLayoutBinding sceneB[4]{};
    sceneB[0]={0,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,1,VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT,nullptr};
    sceneB[1]={1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr};
    sceneB[2]={2,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr};
    sceneB[3]={3,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr};
    VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};sl.bindingCount=4;sl.pBindings=sceneB;
    if(!check(vkCreateDescriptorSetLayout(c.device,&sl,nullptr,&g.sceneLayout),"scene descriptor layout"))return false;
    VkDescriptorSetLayoutBinding mb[4]{};
    mb[0]={0,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,1,VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT,nullptr};
    for(uint32_t i=1;i<4;i++)mb[i]={i,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr};
    VkDescriptorSetLayoutCreateInfo ml{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};ml.bindingCount=4;ml.pBindings=mb;
    if(!check(vkCreateDescriptorSetLayout(c.device,&ml,nullptr,&g.materialLayout),"material descriptor layout"))return false;
    VkDescriptorPoolSize sizes[3]={{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,1},{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,2},{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,MATERIAL_COUNT}};
    VkDescriptorPoolSize imgSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,MATERIAL_COUNT*3+1};
    VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};dp.maxSets=MATERIAL_COUNT+1;dp.poolSizeCount=4;
    VkDescriptorPoolSize all[4]={sizes[0],sizes[1],sizes[2],imgSize};dp.pPoolSizes=all;
    if(!check(vkCreateDescriptorPool(c.device,&dp,nullptr,&g.pool),"descriptor pool"))return false;
    VkDescriptorSetLayout layouts[MATERIAL_COUNT+1];layouts[0]=g.sceneLayout;for(uint32_t i=0;i<MATERIAL_COUNT;i++)layouts[i+1]=g.materialLayout;
    VkDescriptorSet sets[MATERIAL_COUNT+1];VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};ai.descriptorPool=g.pool;ai.descriptorSetCount=MATERIAL_COUNT+1;ai.pSetLayouts=layouts;
    if(!check(vkAllocateDescriptorSets(c.device,&ai,sets),"descriptor sets"))return false;
    g.sceneSet=sets[0];for(uint32_t i=0;i<MATERIAL_COUNT;i++)g.materialSets[i]=sets[i+1];
    VkDescriptorBufferInfo sbi[3]={{g.scene.handle,0,sizeof(SceneUbo)},{g.points.handle,0,sizeof(GpuLight)*MAX_POINTS},{g.spots.handle,0,sizeof(GpuSpot)*MAX_SPOTS}};
    VkWriteDescriptorSet sw[4]{};for(uint32_t i=0;i<3;i++){sw[i]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};sw[i].dstSet=g.sceneSet;sw[i].dstBinding=i;sw[i].descriptorCount=1;sw[i].descriptorType=i?VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;sw[i].pBufferInfo=&sbi[i];}
    VkDescriptorImageInfo shadowInfo{g.shadowSampler,g.shadowMap.view,VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    sw[3]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};sw[3].dstSet=g.sceneSet;sw[3].dstBinding=3;sw[3].descriptorCount=1;sw[3].descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;sw[3].pImageInfo=&shadowInfo;
    vkUpdateDescriptorSets(c.device,4,sw,0,nullptr);
    for(uint32_t i=0;i<MATERIAL_COUNT;i++){
        VkDescriptorBufferInfo db{g.models.handle,0,sizeof(ModelUbo)};
        VkDescriptorImageInfo images[3]={{g.sampler,g.albedo[i].view,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},{g.sampler,g.specular.view,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},{g.sampler,g.emissive.view,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
        VkWriteDescriptorSet writes[4]{};
        writes[0]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};writes[0].dstSet=g.materialSets[i];writes[0].dstBinding=0;writes[0].descriptorCount=1;writes[0].descriptorType=VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;writes[0].pBufferInfo=&db;
        for(uint32_t j=0;j<3;j++){writes[j+1]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};writes[j+1].dstSet=g.materialSets[i];writes[j+1].dstBinding=j+1;writes[j+1].descriptorCount=1;writes[j+1].descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;writes[j+1].pImageInfo=&images[j];}
        vkUpdateDescriptorSets(c.device,4,writes,0,nullptr);
    }
    return true;
}

bool createPipeline(){
    auto& c=graphics::internal::context;
    VkPushConstantRange push{VK_SHADER_STAGE_FRAGMENT_BIT,0,8};
    VkDescriptorSetLayout setLayouts[]={g.sceneLayout,g.materialLayout};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pli.setLayoutCount=2;pli.pSetLayouts=setLayouts;pli.pushConstantRangeCount=1;pli.pPushConstantRanges=&push;
    if(!check(vkCreatePipelineLayout(c.device,&pli,nullptr,&g.layout),"pipeline layout"))return false;
    auto loadShader=[&](const char* path,VkShaderModule& out){FILE*f=fopen(path,"rb");if(!f)return false;fseek(f,0,SEEK_END);long n=ftell(f);rewind(f);if(n<=0||n%4){fclose(f);return false;}std::vector<uint32_t>d(size_t(n)/4);bool ok=fread(d.data(),1,size_t(n),f)==size_t(n);fclose(f);if(!ok)return false;VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};ci.codeSize=size_t(n);ci.pCode=d.data();return check(vkCreateShaderModule(c.device,&ci,nullptr,&out),"shader module");};
    VkShaderModule vs{},fs{};if(!loadShader("shaders/parallelepiped.vert.spv",vs)||!loadShader("shaders/parallelepiped.frag.spv",fs))return false;
    VkPipelineShaderStageCreateInfo stages[2]{};stages[0]={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};stages[0].stage=VK_SHADER_STAGE_VERTEX_BIT;stages[0].module=vs;stages[0].pName="main";stages[1]={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};stages[1].stage=VK_SHADER_STAGE_FRAGMENT_BIT;stages[1].module=fs;stages[1].pName="main";
    VkVertexInputBindingDescription vb{0,sizeof(Vertex),VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription at[4]={{0,0,VK_FORMAT_R32G32B32_SFLOAT,offsetof(Vertex,pos)},{1,0,VK_FORMAT_R32G32B32_SFLOAT,offsetof(Vertex,color)},{2,0,VK_FORMAT_R32G32B32_SFLOAT,offsetof(Vertex,normal)},{3,0,VK_FORMAT_R32G32_SFLOAT,offsetof(Vertex,uv)}};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};vi.vertexBindingDescriptionCount=1;vi.pVertexBindingDescriptions=&vb;vi.vertexAttributeDescriptionCount=4;vi.pVertexAttributeDescriptions=at;
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};ia.topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};vp.viewportCount=1;vp.scissorCount=1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};rs.polygonMode=VK_POLYGON_MODE_FILL;rs.cullMode=VK_CULL_MODE_NONE;rs.lineWidth=1;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};ms.rasterizationSamples=VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};ds.depthTestEnable=VK_TRUE;ds.depthWriteEnable=VK_TRUE;ds.depthCompareOp=VK_COMPARE_OP_LESS_OR_EQUAL;
    VkPipelineColorBlendAttachmentState ca{};ca.colorWriteMask=15;VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};cb.attachmentCount=1;cb.pAttachments=&ca;
    VkDynamicState dyn[]={VK_DYNAMIC_STATE_VIEWPORT,VK_DYNAMIC_STATE_SCISSOR};VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};dy.dynamicStateCount=2;dy.pDynamicStates=dyn;
    VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};pi.stageCount=2;pi.pStages=stages;pi.pVertexInputState=&vi;pi.pInputAssemblyState=&ia;pi.pViewportState=&vp;pi.pRasterizationState=&rs;pi.pMultisampleState=&ms;pi.pDepthStencilState=&ds;pi.pColorBlendState=&cb;pi.pDynamicState=&dy;pi.layout=g.layout;pi.renderPass=c.render_pass;
    VkResult result=vkCreateGraphicsPipelines(c.device,VK_NULL_HANDLE,1,&pi,nullptr,&g.pipeline);
    vkDestroyShaderModule(c.device,vs,nullptr);vkDestroyShaderModule(c.device,fs,nullptr);
    if(result!=VK_SUCCESS)return check(result,"graphics pipeline");
    VkShaderModule shadowVs{}; if(!loadShader("shaders/shadow.vert.spv",shadowVs))return false;
    VkPipelineShaderStageCreateInfo shadowStage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};shadowStage.stage=VK_SHADER_STAGE_VERTEX_BIT;shadowStage.module=shadowVs;shadowStage.pName="main";
    VkVertexInputAttributeDescription shadowAttr{0,0,VK_FORMAT_R32G32B32_SFLOAT,offsetof(Vertex,pos)};
    VkPipelineVertexInputStateCreateInfo svi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};svi.vertexBindingDescriptionCount=1;svi.pVertexBindingDescriptions=&vb;svi.vertexAttributeDescriptionCount=1;svi.pVertexAttributeDescriptions=&shadowAttr;
    VkPipelineRasterizationStateCreateInfo srs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};srs.polygonMode=VK_POLYGON_MODE_FILL;srs.cullMode=VK_CULL_MODE_NONE;srs.frontFace=VK_FRONT_FACE_COUNTER_CLOCKWISE;srs.depthBiasEnable=VK_TRUE;srs.lineWidth=1.0f;
    VkPipelineDepthStencilStateCreateInfo sds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};sds.depthTestEnable=VK_TRUE;sds.depthWriteEnable=VK_TRUE;sds.depthCompareOp=VK_COMPARE_OP_LESS;
    VkPipelineColorBlendStateCreateInfo scb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    VkDynamicState sdyns[]={VK_DYNAMIC_STATE_VIEWPORT,VK_DYNAMIC_STATE_SCISSOR,VK_DYNAMIC_STATE_DEPTH_BIAS};VkPipelineDynamicStateCreateInfo sdy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};sdy.dynamicStateCount=3;sdy.pDynamicStates=sdyns;
    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};rendering.depthAttachmentFormat=g.shadowFormat;
    VkGraphicsPipelineCreateInfo spi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};spi.pNext=&rendering;spi.stageCount=1;spi.pStages=&shadowStage;spi.pVertexInputState=&svi;spi.pInputAssemblyState=&ia;spi.pViewportState=&vp;spi.pRasterizationState=&srs;spi.pMultisampleState=&ms;spi.pDepthStencilState=&sds;spi.pColorBlendState=&scb;spi.pDynamicState=&sdy;spi.layout=g.layout;spi.renderPass=VK_NULL_HANDLE;
    result=vkCreateGraphicsPipelines(c.device,VK_NULL_HANDLE,1,&spi,nullptr,&g.shadowPipeline);vkDestroyShaderModule(c.device,shadowVs,nullptr);
    return check(result,"dynamic-rendering shadow pipeline");
}

bool create(){
    auto& c=graphics::internal::context;
    MeshData mesh=makeCube();g.indexCount=uint32_t(mesh.indices.size());g.cubeIndexCount=36;g.floorFirstIndex=36;
    if(!uploadBuffer(mesh.vertices.data(),mesh.vertices.size()*sizeof(Vertex),VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,g.vertex))return false;
    if(!uploadBuffer(mesh.indices.data(),mesh.indices.size()*sizeof(uint32_t),VK_BUFFER_USAGE_INDEX_BUFFER_BIT,g.index))return false;
    if(!createBuffer(sizeof(SceneUbo),VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,VMA_MEMORY_USAGE_AUTO,g.scene,true))return false;
    if(!createBuffer(sizeof(GpuLight)*MAX_POINTS,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,VMA_MEMORY_USAGE_AUTO,g.points,true))return false;
    if(!createBuffer(sizeof(GpuSpot)*MAX_SPOTS,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,VMA_MEMORY_USAGE_AUTO,g.spots,true))return false;
    VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(c.physical_device,&props);
    VkDeviceSize alignment=std::max<VkDeviceSize>(1,props.limits.minUniformBufferOffsetAlignment);
    g.modelStride=(sizeof(ModelUbo)+alignment-1)&~(alignment-1);
    if(!createBuffer(g.modelStride*MAX_DRAWS,VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,VMA_MEMORY_USAGE_AUTO,g.models,true))return false;
    const char* albedoPaths[MATERIAL_COUNT]={"assets/stone.png","assets/brick.png","assets/metal.png"};
    for(uint32_t i=0;i<MATERIAL_COUNT;i++)if(!loadTexture(albedoPaths[i],g.albedo[i]))return false;
    if(!loadTexture("assets/specular.png",g.specular)||!loadTexture("assets/emissive.png",g.emissive))return false;
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};si.magFilter=VK_FILTER_LINEAR;si.minFilter=VK_FILTER_LINEAR;si.mipmapMode=VK_SAMPLER_MIPMAP_MODE_LINEAR;si.addressModeU=si.addressModeV=si.addressModeW=VK_SAMPLER_ADDRESS_MODE_REPEAT;si.minLod=0;si.maxLod=0;si.maxAnisotropy=1;
    if(!check(vkCreateSampler(c.device,&si,nullptr,&g.sampler),"texture sampler"))return false;
    VkFormatProperties shadowFormatProperties{};vkGetPhysicalDeviceFormatProperties(c.physical_device,g.shadowFormat,&shadowFormatProperties);
    if((shadowFormatProperties.optimalTilingFeatures & (VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT|VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) != (VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT|VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) { std::cerr << "D32 shadow format is not supported for depth sampling\n"; return false; }
    VkImageCreateInfo sii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};sii.imageType=VK_IMAGE_TYPE_2D;sii.format=g.shadowFormat;sii.extent={2048,2048,1};sii.mipLevels=1;sii.arrayLayers=1;sii.samples=VK_SAMPLE_COUNT_1_BIT;sii.tiling=VK_IMAGE_TILING_OPTIMAL;sii.usage=VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT|VK_IMAGE_USAGE_SAMPLED_BIT;sii.initialLayout=VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo sai{};sai.usage=VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if(!check(vmaCreateImage(c.allocator,&sii,&sai,&g.shadowMap.image,&g.shadowMap.allocation,nullptr),"shadow map image"))return false;
    VkImageViewCreateInfo svi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};svi.image=g.shadowMap.image;svi.viewType=VK_IMAGE_VIEW_TYPE_2D;svi.format=g.shadowFormat;svi.subresourceRange={VK_IMAGE_ASPECT_DEPTH_BIT,0,1,0,1};
    if(!check(vkCreateImageView(c.device,&svi,nullptr,&g.shadowMap.view),"shadow map view"))return false;
    VkSamplerCreateInfo ssi{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};ssi.magFilter=VK_FILTER_NEAREST;ssi.minFilter=VK_FILTER_NEAREST;ssi.mipmapMode=VK_SAMPLER_MIPMAP_MODE_NEAREST;ssi.addressModeU=ssi.addressModeV=ssi.addressModeW=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;ssi.borderColor=VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;ssi.compareEnable=VK_TRUE;ssi.compareOp=VK_COMPARE_OP_LESS;ssi.minLod=0;ssi.maxLod=0;
    if(!check(vkCreateSampler(c.device,&ssi,nullptr,&g.shadowSampler),"shadow comparison sampler"))return false;
    if(!createDescriptors()||!createPipeline())return false;
    g.ready=true;return true;
}
void writeModel(uint32_t id,const Object&o,bool unlit=false){
    ModelUbo u{};u.model=modelMatrix(o);u.albedo={o.tint[0],o.tint[1],o.tint[2],1};u.specular={o.spec[0],o.spec[1],o.spec[2],1};u.params={o.shininess,unlit?1.f:0.f,1,0};
    std::memcpy(static_cast<char*>(g.models.mapped)+g.modelStride*id,&u,sizeof(u));vmaFlushAllocation(graphics::internal::context.allocator,g.models.allocation,g.modelStride*id,sizeof(u));
}
void updateScene(){
    auto& c=graphics::internal::context;float aspect=float(c.swapchain_extent.width)/float(std::max(1u,c.swapchain_extent.height));
    Vec3 front=norm({cosf(yaw)*cosf(pitch),sinf(pitch),sinf(yaw)*cosf(pitch)});
    Mat4 vp=mul(perspective(fov*PI/180,aspect,.1f,100),lookAt(cameraPos,{cameraPos.x+front.x,cameraPos.y+front.y,cameraPos.z+front.z},{0,1,0}));
    SceneUbo s{};s.viewProj=vp;Vec3 lightDir=norm({dir[0],dir[1],dir[2]});Vec3 lightEye={-lightDir.x*12.0f,-lightDir.y*12.0f,-lightDir.z*12.0f};Mat4 lightView=lookAt(lightEye,{0,0,0},{0,1,0});s.lightViewProj=mul(ortho(shadowArea,0.1f,35.0f),lightView);s.camera={cameraPos.x,cameraPos.y,cameraPos.z,1};s.ambient={ambient,ambient,ambient,1};
    Vec3 d=norm({dir[0],dir[1],dir[2]});s.dirDirection={d.x,d.y,d.z,0};s.dirColor={dirColor[0],dirColor[1],dirColor[2],1};s.counts={float(pointLights.size()),float(spotLights.size()),0,0};
    std::memcpy(g.scene.mapped,&s,sizeof(s));vmaFlushAllocation(graphics::internal::context.allocator,g.scene.allocation,0,sizeof(s));
    std::array<GpuLight,MAX_POINTS> p{};for(size_t i=0;i<pointLights.size();i++){auto&l=pointLights[i];p[i].position={l.pos.x,l.pos.y,l.pos.z,1};p[i].color={l.color[0]*l.intensity,l.color[1]*l.intensity,l.color[2]*l.intensity,1};}
    std::memcpy(g.points.mapped,p.data(),sizeof(p));vmaFlushAllocation(graphics::internal::context.allocator,g.points.allocation,0,sizeof(p));
    std::array<GpuSpot,MAX_SPOTS> q{};for(size_t i=0;i<spotLights.size();i++){auto&l=spotLights[i];Vec3 nd=norm(l.dir);q[i].position={l.pos.x,l.pos.y,l.pos.z,1};q[i].direction={nd.x,nd.y,nd.z,0};q[i].color={l.color[0]*l.intensity,l.color[1]*l.intensity,l.color[2]*l.intensity,1};q[i].cone={cosf(l.inner*PI/180),cosf(l.outer*PI/180),0,0};}
    std::memcpy(g.spots.mapped,q.data(),sizeof(q));vmaFlushAllocation(graphics::internal::context.allocator,g.spots.allocation,0,sizeof(q));
}
void cleanup(){
    auto& c=graphics::internal::context;if(c.device)vkDeviceWaitIdle(c.device);
    if(g.pipeline)vkDestroyPipeline(c.device,g.pipeline,nullptr);if(g.shadowPipeline)vkDestroyPipeline(c.device,g.shadowPipeline,nullptr);if(g.layout)vkDestroyPipelineLayout(c.device,g.layout,nullptr);
    if(g.pool)vkDestroyDescriptorPool(c.device,g.pool,nullptr);if(g.sceneLayout)vkDestroyDescriptorSetLayout(c.device,g.sceneLayout,nullptr);if(g.materialLayout)vkDestroyDescriptorSetLayout(c.device,g.materialLayout,nullptr);
    if(g.sampler)vkDestroySampler(c.device,g.sampler,nullptr);if(g.shadowSampler)vkDestroySampler(c.device,g.shadowSampler,nullptr);destroyTexture(g.shadowMap);
    for(auto&t:g.albedo)destroyTexture(t);destroyTexture(g.specular);destroyTexture(g.emissive);
    destroyBuffer(g.scene);destroyBuffer(g.points);destroyBuffer(g.spots);destroyBuffer(g.models);destroyBuffer(g.vertex);destroyBuffer(g.index);g={};
}
} // namespace

bool initialize(){object=Object{};return create();}
void shutdown(){cleanup();}

void update(double time){
    if(previousTime==0)previousTime=time;float dt=float(std::clamp(time-previousTime,0.0,.1));previousTime=time;animationTime=float(time);
    ImGui::Begin("Lab 4 — Shadow mapping");
    ImGui::Text("Variant 3: parallelepiped | Vulkan + Blinn-Phong");
    if(ImGui::CollapsingHeader("Camera",ImGuiTreeNodeFlags_DefaultOpen)){ImGui::SliderFloat3("Position",&cameraPos.x,-10,10);ImGui::SliderAngle("Yaw",&yaw,-180,180);ImGui::SliderAngle("Pitch",&pitch,-89,89);ImGui::SliderFloat("Field of view",&fov,25,100,"%.1f deg");}
    if(ImGui::CollapsingHeader("Model and material",ImGuiTreeNodeFlags_DefaultOpen)){
        ImGui::SliderFloat3("Position",&object.pos.x,-3,3);ImGui::SliderFloat3("Rotation",&object.rot.x,-PI,PI);ImGui::SliderFloat3("Scale",&object.size.x,.1f,3);
        const char* names[]={"Stone","Brick","Metal"};ImGui::Combo("Albedo texture",&selectedMaterial,names,MATERIAL_COUNT);
        ImGui::ColorEdit3("Texture tint",object.tint);ImGui::ColorEdit3("Specular tint",object.spec);ImGui::SliderFloat("Shininess",&object.shininess,1,256);
        ImGui::Checkbox("Animated multi-sampling",&fancySampling);ImGui::Checkbox("Rotate model",&animate);
    }
    if(ImGui::CollapsingHeader("Ambient and directional light",ImGuiTreeNodeFlags_DefaultOpen)){ImGui::SliderFloat("Ambient intensity",&ambient,0,1);ImGui::SliderFloat3("Direction",dir,-1,1);ImGui::ColorEdit3("Directional color",dirColor);}
    if(ImGui::CollapsingHeader("Point lights",ImGuiTreeNodeFlags_DefaultOpen)){
        if(pointLights.size()<MAX_POINTS&&ImGui::Button("+ Add point light"))pointLights.push_back({{1,1,1},{1,.8f,.55f},12});
        for(size_t i=0;i<pointLights.size();i++){ImGui::PushID(int(i));char label[32];std::snprintf(label,sizeof(label),"Point light %d",int(i+1));if(ImGui::TreeNode(label)){auto&l=pointLights[i];ImGui::SliderFloat3("Position",&l.pos.x,-5,5);ImGui::ColorEdit3("Color",l.color);ImGui::SliderFloat("Intensity",&l.intensity,0,80);if(ImGui::Button("Remove")){pointLights.erase(pointLights.begin()+i);ImGui::TreePop();ImGui::PopID();break;}ImGui::TreePop();}ImGui::PopID();}
    }
    if(ImGui::CollapsingHeader("Spot lights")){
        if(spotLights.size()<MAX_SPOTS&&ImGui::Button("+ Add spotlight"))spotLights.push_back({{0,2,2},{0,-1,-1},{.7f,.8f,1},18,15,25});
        for(size_t i=0;i<spotLights.size();i++){ImGui::PushID(100+int(i));char label[32];std::snprintf(label,sizeof(label),"Spotlight %d",int(i+1));if(ImGui::TreeNode(label)){auto&l=spotLights[i];ImGui::SliderFloat3("Position",&l.pos.x,-5,5);ImGui::SliderFloat3("Direction",&l.dir.x,-1,1);ImGui::ColorEdit3("Color",l.color);ImGui::SliderFloat("Intensity",&l.intensity,0,100);ImGui::SliderFloat("Inner angle",&l.inner,1,85);ImGui::SliderFloat("Outer angle",&l.outer,l.inner,89);if(ImGui::Button("Remove")){spotLights.erase(spotLights.begin()+i);ImGui::TreePop();ImGui::PopID();break;}ImGui::TreePop();}ImGui::PopID();}
    }
    if(ImGui::CollapsingHeader("Light visualizers")){ImGui::Checkbox("Show point light markers",&showPointViz);ImGui::Checkbox("Show spotlight markers",&showSpotViz);}
    if(ImGui::CollapsingHeader("Shadow mapping",ImGuiTreeNodeFlags_DefaultOpen)){
        ImGui::SliderFloat("Orthographic coverage",&shadowArea,3.0f,25.0f,"%.1f");
        ImGui::SliderFloat("Depth bias",&depthBias,0.0001f,0.01f,"%.5f");
    }
    ImGui::ColorEdit3("Background",clearColor);ImGui::End();
    if(animate)object.rot.y+=dt*.5f;updateScene();
}

void render(const graphics::internal::FrameData& fd){
    if(!g.ready||fd.command_buffer==VK_NULL_HANDLE)return;auto&c=graphics::internal::context;VkCommandBuffer cmd=fd.command_buffer;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;if(vkBeginCommandBuffer(cmd,&bi)!=VK_SUCCESS)return;
    VkImageMemoryBarrier toDepth{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};toDepth.srcAccessMask=0;toDepth.dstAccessMask=VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;toDepth.oldLayout=VK_IMAGE_LAYOUT_UNDEFINED;toDepth.newLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;toDepth.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;toDepth.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;toDepth.image=g.shadowMap.image;toDepth.subresourceRange={VK_IMAGE_ASPECT_DEPTH_BIT,0,1,0,1};
    static bool shadowInitialized=false;if(shadowInitialized){toDepth.oldLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;toDepth.srcAccessMask=VK_ACCESS_SHADER_READ_BIT;}
    vkCmdPipelineBarrier(cmd,shadowInitialized?VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT:VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,0,0,nullptr,0,nullptr,1,&toDepth);
    VkClearValue shadowClear{};shadowClear.depthStencil={1.0f,0};VkRenderingAttachmentInfo depthAttachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};depthAttachment.imageView=g.shadowMap.view;depthAttachment.imageLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;depthAttachment.loadOp=VK_ATTACHMENT_LOAD_OP_CLEAR;depthAttachment.storeOp=VK_ATTACHMENT_STORE_OP_STORE;depthAttachment.clearValue=shadowClear;
    VkRenderingInfo shadowRendering{VK_STRUCTURE_TYPE_RENDERING_INFO};shadowRendering.renderArea={{0,0},{2048,2048}};shadowRendering.layerCount=1;shadowRendering.pDepthAttachment=&depthAttachment;
    vkCmdBeginRendering(cmd,&shadowRendering);VkViewport svp{0,0,2048,2048,0,1};VkRect2D ssr{{0,0},{2048,2048}};vkCmdSetViewport(cmd,0,1,&svp);vkCmdSetScissor(cmd,0,1,&ssr);vkCmdSetDepthBias(cmd,depthBias,0.0f,1.25f);
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,g.shadowPipeline);VkDeviceSize soff=0;vkCmdBindVertexBuffers(cmd,0,1,&g.vertex.handle,&soff);vkCmdBindIndexBuffer(cmd,g.index.handle,0,VK_INDEX_TYPE_UINT32);vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,g.layout,0,1,&g.sceneSet,0,nullptr);
    auto shadowDraw=[&](uint32_t id,const Object&o,uint32_t count,uint32_t first){writeModel(id,o);uint32_t dyn=uint32_t(g.modelStride*id);VkDescriptorSet set=g.materialSets[0];vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,g.layout,1,1,&set,1,&dyn);vkCmdDrawIndexed(cmd,count,1,first,0,0);};
    shadowDraw(0,object,g.cubeIndexCount,0);Object floorObject;floorObject.pos={0,0,0};floorObject.size={1,1,1};shadowDraw(1,floorObject,6,g.floorFirstIndex);vkCmdEndRendering(cmd);
    VkImageMemoryBarrier toRead{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};toRead.srcAccessMask=VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;toRead.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;toRead.oldLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;toRead.newLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;toRead.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;toRead.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;toRead.image=g.shadowMap.image;toRead.subresourceRange={VK_IMAGE_ASPECT_DEPTH_BIT,0,1,0,1};vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT|VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,0,0,nullptr,0,nullptr,1,&toRead);shadowInitialized=true;
    VkClearValue cv[2]{};cv[0].color={{clearColor[0],clearColor[1],clearColor[2],clearColor[3]}};cv[1].depthStencil={1,0};
    VkRenderPassBeginInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};rp.renderPass=c.render_pass;rp.framebuffer=fd.framebuffer;rp.renderArea.extent=c.swapchain_extent;rp.clearValueCount=2;rp.pClearValues=cv;vkCmdBeginRenderPass(cmd,&rp,VK_SUBPASS_CONTENTS_INLINE);
    VkViewport vp{0,0,float(c.swapchain_extent.width),float(c.swapchain_extent.height),0,1};VkRect2D sr{{0,0},c.swapchain_extent};vkCmdSetViewport(cmd,0,1,&vp);vkCmdSetScissor(cmd,0,1,&sr);
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,g.pipeline);VkDeviceSize offset=0;vkCmdBindVertexBuffers(cmd,0,1,&g.vertex.handle,&offset);vkCmdBindIndexBuffer(cmd,g.index.handle,0,VK_INDEX_TYPE_UINT32);
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,g.layout,0,1,&g.sceneSet,0,nullptr);
    struct Push {float time;int fancy;} push{animationTime,fancySampling?1:0};vkCmdPushConstants(cmd,g.layout,VK_SHADER_STAGE_FRAGMENT_BIT,0,sizeof(push),&push);
    auto draw=[&](uint32_t id,const Object&o,bool unlit,int material){
        writeModel(id,o,unlit);uint32_t dyn=uint32_t(g.modelStride*id);VkDescriptorSet set=g.materialSets[material];
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,g.layout,1,1,&set,1,&dyn);
        vkCmdDrawIndexed(cmd,g.cubeIndexCount,1,0,0,0);
    };
    draw(0,object,false,selectedMaterial);floorObject.pos={0,0,0};floorObject.size={1,1,1};writeModel(1,floorObject);uint32_t floorDyn=uint32_t(g.modelStride);VkDescriptorSet floorSet=g.materialSets[selectedMaterial];vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,g.layout,1,1,&floorSet,1,&floorDyn);vkCmdDrawIndexed(cmd,6,1,g.floorFirstIndex,0,0);uint32_t id=2;
    if(showPointViz)for(auto&l:pointLights){Object m;m.pos=l.pos;m.size={.13f,.13f,.13f};m.tint[0]=l.color[0];m.tint[1]=l.color[1];m.tint[2]=l.color[2];draw(id++,m,true,0);}
    if(showSpotViz)for(auto&l:spotLights){Object m;m.pos=l.pos;m.size={.16f,.16f,.16f};m.tint[0]=l.color[0];m.tint[1]=l.color[1];m.tint[2]=l.color[2];draw(id++,m,true,0);}
    vkCmdEndRenderPass(cmd);vkEndCommandBuffer(cmd);
}
} // namespace application
