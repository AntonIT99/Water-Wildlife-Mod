package com.wolffsmod.waterwildlife.client;

import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.math.Axis;
import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.entity.WhaleFall;
import com.wolffsmod.waterwildlife.platform.PosedModel;
import com.wolffsmod.waterwildlife.platform.PosedRenderer;
import software.bernie.geckolib.cache.object.GeoBone;

import net.minecraft.client.renderer.entity.EntityRendererProvider;
import net.minecraft.resources.ResourceLocation;

/** Draws a dead whale: the model of the living one on its side, in the colours of a carcass, or its skeleton. */
public class WhaleFallRenderer extends PosedRenderer<WhaleFall>
{
    /** Half the width of the living model, on which it lies, in blocks. */
    private static final float HALF_WIDTH = 0.95F;
    /** The middle of its height, around which it is turned. */
    private static final float MIDDLE = 1.2F;
    /** It has sunk into the mud a little. */
    private static final float SUNK = 0.35F;
    /** From this distance on, in blocks, the simple version of the skeleton does. */
    private static final double SIMPLE_FROM = 64.0;

    private boolean far;

    public WhaleFallRenderer(EntityRendererProvider.Context context)
    {
        super(context, new Model(), false);
        this.shadowRadius = 0.0F;
    }

    @Override
    protected void pose(WhaleFall whale, PoseStack poseStack, float partialTick)
    {
        this.far = whale.isBare() && this.entityRenderDispatcher.distanceToSqr(whale) > SIMPLE_FROM * SIMPLE_FROM;
        poseStack.mulPose(Axis.XP.rotationDegrees(-whale.getXRot()));
        // The bones lie in the mud as they were modelled.
        if (whale.isBare())
            return;
        poseStack.translate(0.0F, HALF_WIDTH - SUNK, 0.0F);
        poseStack.mulPose(Axis.ZP.rotationDegrees(82.0F));
        poseStack.translate(0.0F, -MIDDLE, 0.0F);
    }

    @Override
    protected boolean isDrawn(GeoBone bone)
    {
        // The living model also has the parts of a male, which lie in the same places.
        return !bone.getName().endsWith("_male") && bone.getName().endsWith("_far") == this.far;
    }

    @Override
    protected boolean isGlowing(GeoBone bone)
    {
        return false;
    }

    @Override
    protected boolean isClear(GeoBone bone)
    {
        return false;
    }

    private static class Model extends PosedModel<WhaleFall>
    {
        private final ResourceLocation carcass = WaterWildlife.id("geo/entity/sperm_whale.geo.json");
        private final ResourceLocation carcassTexture = WaterWildlife.id("textures/entity/whale_carcass.png");

        Model()
        {
            super(WaterWildlife.id("whale_fall"));
        }

        @Override
        public ResourceLocation getModelResource(WhaleFall whale)
        {
            return whale.isBare() ? super.getModelResource(whale) : this.carcass;
        }

        @Override
        public ResourceLocation getTextureResource(WhaleFall whale)
        {
            return whale.isBare() ? super.getTextureResource(whale) : this.carcassTexture;
        }

        /** The bones are the living whale's too, and may still hold its last movement. */
        @Override
        protected void pose(WhaleFall whale, float partialTick)
        {
            if (!whale.isBare())
                getBakedModel(this.carcass).topLevelBones().forEach(Model::rest);
        }

        private static void rest(GeoBone bone)
        {
            var rest = bone.getInitialSnapshot();
            bone.setRotX(rest.getRotX());
            bone.setRotY(rest.getRotY());
            bone.setRotZ(rest.getRotZ());
            bone.setPosX(0.0F);
            bone.setPosY(0.0F);
            bone.setPosZ(0.0F);
            bone.getChildBones().forEach(Model::rest);
        }
    }
}
