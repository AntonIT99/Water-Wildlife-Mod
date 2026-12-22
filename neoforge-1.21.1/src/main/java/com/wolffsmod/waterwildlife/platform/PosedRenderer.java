package com.wolffsmod.waterwildlife.platform;

import com.mojang.blaze3d.vertex.PoseStack;
import software.bernie.geckolib.animatable.GeoEntity;
import software.bernie.geckolib.model.GeoModel;
import software.bernie.geckolib.renderer.GeoEntityRenderer;

import net.minecraft.client.renderer.entity.EntityRendererProvider;
import net.minecraft.world.entity.Entity;

/** A GeckoLib renderer that lets its subclass pose the whole model, after it was turned to face its way. */
public abstract class PosedRenderer<T extends Entity & GeoEntity> extends GeoEntityRenderer<T>
{
    protected PosedRenderer(EntityRendererProvider.Context context, GeoModel<T> model)
    {
        super(context, model);
    }

    protected abstract void pose(T entity, PoseStack poseStack, float partialTick);

    @Override
    protected void applyRotations(T entity, PoseStack poseStack, float ageInTicks, float rotationYaw, float partialTick, float nativeScale)
    {
        super.applyRotations(entity, poseStack, ageInTicks, rotationYaw, partialTick, nativeScale);
        pose(entity, poseStack, partialTick);
    }
}
