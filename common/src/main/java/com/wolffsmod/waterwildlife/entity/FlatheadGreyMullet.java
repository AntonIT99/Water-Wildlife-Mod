package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Flathead grey mullet, Großkopfmeeräsche, mulet cabot. Grazes the bottom of warm and temperate coasts all over the world. */
public class FlatheadGreyMullet extends WildFish
{
    public FlatheadGreyMullet(EntityType<? extends FlatheadGreyMullet> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.FLATHEAD_GREY_MULLET;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.flathead_grey_mullet.";
    }
}
