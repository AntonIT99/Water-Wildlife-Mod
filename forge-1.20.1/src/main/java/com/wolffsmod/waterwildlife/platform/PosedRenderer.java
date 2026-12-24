package com.wolffsmod.waterwildlife.platform;

import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.blaze3d.vertex.VertexConsumer;
import org.jetbrains.annotations.Nullable;
import software.bernie.geckolib.animatable.GeoEntity;
import software.bernie.geckolib.cache.object.BakedGeoModel;
import software.bernie.geckolib.cache.object.GeoBone;
import software.bernie.geckolib.model.GeoModel;
import software.bernie.geckolib.renderer.GeoEntityRenderer;
import software.bernie.geckolib.renderer.GeoRenderer;
import software.bernie.geckolib.renderer.layer.GeoRenderLayer;

import net.minecraft.client.renderer.LightTexture;
import net.minecraft.client.renderer.MultiBufferSource;
import net.minecraft.client.renderer.RenderType;
import net.minecraft.client.renderer.entity.EntityRendererProvider;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.Entity;

/**
 * A GeckoLib renderer that lets its subclass pose the whole model, after it was turned to face its way,
 * and choose which bones to draw.
 */
public abstract class PosedRenderer<T extends Entity & GeoEntity> extends GeoEntityRenderer<T>
{
    private boolean drawsClear;

    /**
     * @param clearSkin
     *            whether some of its bones are clear
     */
    protected PosedRenderer(EntityRendererProvider.Context context, GeoModel<T> model, boolean clearSkin)
    {
        super(context, model);
        if (clearSkin)
            addRenderLayer(new ClearSkin(this));
    }

    protected abstract void pose(T entity, PoseStack poseStack, float partialTick);

    /** Whether to draw what hangs on this bone itself; the bones below it are asked for one by one. */
    protected abstract boolean isDrawn(GeoBone bone);

    /** Whether what hangs on this bone itself gives light, so that it is as bright in the dark as by day. */
    protected abstract boolean isGlowing(GeoBone bone);

    /** Whether one can see through what hangs on this bone itself. */
    protected abstract boolean isClear(GeoBone bone);

    @Override
    public void renderCubesOfBone(PoseStack poseStack, GeoBone bone, VertexConsumer buffer, int light, int overlay, float red, float green, float blue, float alpha)
    {
        if (isDrawn(bone) && isClear(bone) == this.drawsClear)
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

    /**
     * The clear parts, drawn once all others are. Were both drawn together, the game would sort them face by face, and
     * where it takes a clear one first, what lies behind that is missing.
     */
    private class ClearSkin extends GeoRenderLayer<T>
    {
        ClearSkin(GeoRenderer<T> renderer)
        {
            super(renderer);
        }

        @Override
        public void render(PoseStack poseStack, T entity, BakedGeoModel model, @Nullable RenderType usual, MultiBufferSource buffers, @Nullable VertexConsumer usualBuffer, float partialTick,
            int light, int overlay)
        {
            // An invisible animal has none.
            if (usual == null)
                return;
            RenderType clear = RenderType.entityTranslucent(getTextureResource(entity));
            PosedRenderer.this.drawsClear = true;
            getRenderer().reRender(model, poseStack, buffers, entity, clear, buffers.getBuffer(clear), partialTick, light, overlay, 1.0F, 1.0F, 1.0F, 1.0F);
            PosedRenderer.this.drawsClear = false;
        }
    }
}
