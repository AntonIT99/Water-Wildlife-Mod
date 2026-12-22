package com.wolffsmod.waterwildlife.client;

import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.math.Axis;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.platform.PosedRenderer;
import software.bernie.geckolib.model.DefaultedEntityGeoModel;

import net.minecraft.client.renderer.entity.EntityRendererProvider;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.util.Mth;

/** Draws a fish from the geo, animation and texture files named after it, at its own length and tilt. */
public class WildFishRenderer<T extends WildFish> extends PosedRenderer<T>
{
    private static final float SHADOW_RADIUS = 0.08F;

    public WildFishRenderer(EntityRendererProvider.Context context, ResourceLocation id)
    {
        super(context, new DefaultedEntityGeoModel<>(id));
        this.shadowRadius = SHADOW_RADIUS;
    }

    @Override
    protected void pose(T fish, PoseStack poseStack, float partialTick)
    {
        float middle = fish.getBbHeight() / 2.0F;
        poseStack.translate(0.0F, middle, 0.0F);
        poseStack.mulPose(Axis.XP.rotationDegrees(-Mth.lerp(partialTick, fish.xRotO, fish.getXRot())));
        poseStack.translate(0.0F, -middle, 0.0F);
        poseStack.scale(fish.sizeScale(), fish.sizeScale(), fish.sizeScale());
    }
}
