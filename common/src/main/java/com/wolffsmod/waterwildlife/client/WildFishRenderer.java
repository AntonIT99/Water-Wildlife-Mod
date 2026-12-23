package com.wolffsmod.waterwildlife.client;

import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.math.Axis;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.platform.PosedRenderer;
import org.joml.Matrix4f;
import software.bernie.geckolib.cache.object.GeoBone;

import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.MultiBufferSource;
import net.minecraft.client.renderer.entity.EntityRendererProvider;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.util.Mth;

/**
 * Draws a fish from the geo, animation and texture files named after it, at its own length and tilt.
 *
 * <p>
 * Its model holds a second, much simpler skin for fish that are small on the screen: a bone "body" that
 * looks different from afar has a child "body_far" with what to draw instead, or with nothing.
 */
public class WildFishRenderer<T extends WildFish> extends PosedRenderer<T>
{
    private static final float SHADOW_RADIUS = 0.08F;
    private static final String FAR = "_far";
    /** Pixels from snout to tail below which nobody can tell the two skins apart. */
    private static final float FAR_BELOW = 32.0F;

    /** GeckoLib raises every model by this much, in blocks: a third of a neon tetra, which would swim above its own hitbox. */
    private static final float RAISED = 0.01F;

    private boolean far;

    public WildFishRenderer(EntityRendererProvider.Context context, ResourceLocation id)
    {
        super(context, new WildFishModel<>(id, context.getResourceManager()));
        this.shadowRadius = SHADOW_RADIUS;
    }

    @Override
    public void render(T fish, float yaw, float partialTick, PoseStack poseStack, MultiBufferSource buffers, int light)
    {
        this.far = lengthOnScreen(fish) < FAR_BELOW;
        // Read right after this. One that has gone into the ground would leave its shadow behind.
        this.shadowRadius = fish.isHidden() ? 0.0F : SHADOW_RADIUS;
        super.render(fish, yaw, partialTick, poseStack, buffers, light);
    }

    /** In pixels, seen from the side. The projection knows the field of view, so a spyglass shows the full model. */
    private float lengthOnScreen(T fish)
    {
        Matrix4f projection = RenderSystem.getProjectionMatrix();
        if (projection.m23() == 0.0F) // no perspective: a fish in a menu, which has no distance
        {
            return Float.MAX_VALUE;
        }
        float distance = Mth.sqrt((float) this.entityRenderDispatcher.distanceToSqr(fish));
        float halfHeight = Minecraft.getInstance().getWindow().getHeight() / 2.0F;
        return (float) fish.lengthInBlocks() * projection.m11() * halfHeight / Math.max(distance, 0.1F);
    }

    @Override
    protected boolean isDrawn(GeoBone bone)
    {
        return this.far ? !hasFarVersion(bone) : !isFarVersion(bone);
    }

    private static boolean isFarVersion(GeoBone bone)
    {
        return bone.getName().endsWith(FAR);
    }

    private static boolean hasFarVersion(GeoBone bone)
    {
        for (GeoBone child : bone.getChildBones())
        {
            if (isFarVersion(child))
            {
                return true;
            }
        }
        return false;
    }

    @Override
    protected void pose(T fish, PoseStack poseStack, float partialTick)
    {
        float middle = fish.getBbHeight() / 2.0F;
        poseStack.translate(0.0F, middle, 0.0F);
        poseStack.mulPose(Axis.XP.rotationDegrees(-Mth.lerp(partialTick, fish.xRotO, fish.getXRot())));
        poseStack.translate(0.0F, -middle, 0.0F);
        poseStack.scale(fish.sizeScale(), fish.sizeScale(), fish.sizeScale());
        poseStack.translate(0.0F, -RAISED, 0.0F);
    }
}
