package com.wolffsmod.waterwildlife.platform;

import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.blaze3d.vertex.VertexConsumer;
import software.bernie.geckolib.animatable.GeoEntity;
import software.bernie.geckolib.cache.object.GeoBone;
import software.bernie.geckolib.model.GeoModel;
import software.bernie.geckolib.renderer.GeoEntityRenderer;

import net.minecraft.client.renderer.LightTexture;
import net.minecraft.client.renderer.entity.EntityRendererProvider;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.Entity;

/**
 * A GeckoLib renderer that lets its subclass pose the whole model, after it was turned to face its way,
 * and choose which bones to draw.
 */
public abstract class PosedRenderer<T extends Entity & GeoEntity> extends GeoEntityRenderer<T>
{
    protected PosedRenderer(EntityRendererProvider.Context context, GeoModel<T> model)
    {
        super(context, model);
    }

    protected abstract void pose(T entity, PoseStack poseStack, float partialTick);

    /** Whether to draw what hangs on this bone itself; the bones below it are asked for one by one. */
    protected abstract boolean isDrawn(GeoBone bone);

    /** Whether what hangs on this bone itself gives light, so that it is as bright in the dark as by day. */
    protected abstract boolean isGlowing(GeoBone bone);

    @Override
    public void renderCubesOfBone(PoseStack poseStack, GeoBone bone, VertexConsumer buffer, int light, int overlay, float red, float green, float blue, float alpha)
    {
        if (isDrawn(bone))
        {
            super.renderCubesOfBone(poseStack, bone, buffer, isGlowing(bone) ? LightTexture.FULL_BRIGHT : light, overlay, red, green, blue, alpha);
        }
    }

    @Override
    protected void applyRotations(T entity, PoseStack poseStack, float ageInTicks, float rotationYaw, float partialTick)
    {
        // GeckoLib turns a passenger as its vehicle is turned, but a lamprey stands off the flank.
        float yaw = entity.isPassenger() ? Mth.rotLerp(partialTick, entity.yRotO, entity.getYRot()) : rotationYaw;
        super.applyRotations(entity, poseStack, ageInTicks, yaw, partialTick);
        pose(entity, poseStack, partialTick);
    }
}
