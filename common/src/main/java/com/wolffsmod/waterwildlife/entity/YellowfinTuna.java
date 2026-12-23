package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Yellowfin tuna, Gelbflossen-Thun, thon jaune. */
public class YellowfinTuna extends WildFish
{
    public YellowfinTuna(EntityType<? extends YellowfinTuna> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.YELLOWFIN_TUNA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.yellowfin_tuna.";
    }
}
