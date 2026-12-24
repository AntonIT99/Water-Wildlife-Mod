package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Thicklip grey mullet, Dicklippige Meeräsche, mulet lippu. The large mullet of harbours, with a thick upper lip. */
public class ThicklipGreyMullet extends WildFish
{
    public ThicklipGreyMullet(EntityType<? extends ThicklipGreyMullet> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.THICKLIP_GREY_MULLET;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.thicklip_grey_mullet.";
    }
}
