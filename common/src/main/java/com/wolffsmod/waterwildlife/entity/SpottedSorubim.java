package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Spotted sorubim, Gefleckter Spatelwels, sorubim tacheté. Great night hunter of the Paraná and São Francisco. */
public class SpottedSorubim extends WildFish
{
    public SpottedSorubim(EntityType<? extends SpottedSorubim> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SPOTTED_SORUBIM;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.spotted_sorubim.";
    }
}
