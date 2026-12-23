package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Murray cod, Murray Cod, morue de Murray. Waits at its sunken log, the largest hunter of temperate Australia. */
public class MurrayCod extends WildFish
{
    public MurrayCod(EntityType<? extends MurrayCod> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MURRAY_COD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.murray_cod.";
    }
}
