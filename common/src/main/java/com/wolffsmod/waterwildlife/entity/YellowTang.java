package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Yellow tang, Gelber Segeldoktorfisch, chirurgien jaune. All yellow, with a white spine at the tail. */
public class YellowTang extends WildFish
{
    public YellowTang(EntityType<? extends YellowTang> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.YELLOW_TANG;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.yellow_tang.";
    }
}
