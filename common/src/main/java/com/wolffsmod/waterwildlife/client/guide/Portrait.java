package com.wolffsmod.waterwildlife.client.guide;

import com.mojang.blaze3d.platform.Lighting;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.math.Axis;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import org.joml.Vector3f;

import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.renderer.LightTexture;
import net.minecraft.client.renderer.entity.EntityRenderDispatcher;
import net.minecraft.util.Mth;
import net.minecraft.world.level.Level;

/** A living picture of a species: its real model, swimming on the spot, or no more than its outline. */
final class Portrait
{
    /** Side on, so that the whole fish shows, but turning a little to either side, so that its body does. */
    private static final float SIDE = 90.0F;
    private static final float TURN = 22.0F;
    private static final float TURN_TICKS = 160.0F;
    private static final double IN_FRONT_OF_PAGE = 100.0;
    /** From above and in front. Vanilla's own lights for a menu differ between the versions, as does what they expect of the model. */
    private static final Vector3f LIGHT = new Vector3f(0.2F, -1.0F, -1.0F).normalize();
    private static final Vector3f SECOND_LIGHT = new Vector3f(-0.2F, -1.0F, 0.0F).normalize();

    private final WildSpecies species;
    private final WildFish fish;
    private final boolean outline;

    Portrait(WildSpecies species, Level level, boolean outline)
    {
        this.species = species;
        this.fish = species.type().get().create(level);
        this.fish.setLength(species.biology().typicalLength());
        this.fish.showInBook();
        this.outline = outline;
    }

    WildSpecies species()
    {
        return this.species;
    }

    /** The animation follows the age of the fish, and this one is in no world that would let it grow older. */
    void tick()
    {
        this.fish.tickCount++;
    }

    /** Fills a box, as far as the shape of the fish allows. */
    void draw(GuiGraphics graphics, int x, int y, int width, int height, float partialTick)
    {
        double scale = Math.min(width / (1.05 * this.fish.lengthInBlocks()), height / (1.3 * this.fish.getBbHeight()));
        turn(SIDE + TURN * Mth.sin((this.fish.tickCount + partialTick) * Mth.TWO_PI / TURN_TICKS));

        PoseStack pose = graphics.pose();
        pose.pushPose();
        pose.translate(x + width / 2.0, y + height / 2.0, IN_FRONT_OF_PAGE);
        // On a screen, down is up. Only the matrix of places: mirrored normals would light the fish from inside.
        pose.last().pose().scale((float) scale, (float) scale, (float) -scale);
        pose.mulPose(Axis.ZP.rotationDegrees(180.0F));
        pose.translate(0.0, -this.fish.getBbHeight() / 2.0, 0.0);

        graphics.flush();
        RenderSystem.setShaderLights(LIGHT, SECOND_LIGHT);
        if (this.outline)
            RenderSystem.setShaderColor(0.0F, 0.0F, 0.0F, 1.0F);
        EntityRenderDispatcher dispatcher = Minecraft.getInstance().getEntityRenderDispatcher();
        dispatcher.setRenderShadow(false);
        RenderSystem.runAsFancy(() -> dispatcher.render(this.fish, 0.0, 0.0, 0.0, 0.0F, partialTick, pose, graphics.bufferSource(), LightTexture.FULL_BRIGHT));
        graphics.flush();
        dispatcher.setRenderShadow(true);
        RenderSystem.setShaderColor(1.0F, 1.0F, 1.0F, 1.0F);
        Lighting.setupFor3DItems();
        pose.popPose();
    }

    private void turn(float yaw)
    {
        this.fish.setYRot(yaw);
        this.fish.yRotO = yaw;
        this.fish.yBodyRot = yaw;
        this.fish.yBodyRotO = yaw;
        this.fish.yHeadRot = yaw;
        this.fish.yHeadRotO = yaw;
    }
}
