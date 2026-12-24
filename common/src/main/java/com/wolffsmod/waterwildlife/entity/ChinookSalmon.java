package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Chinook salmon, Königslachs, saumon royal. The largest Pacific salmon. */
public class ChinookSalmon extends WildFish
{
    public ChinookSalmon(EntityType<? extends ChinookSalmon> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CHINOOK_SALMON;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.chinook_salmon.";
    }
}
