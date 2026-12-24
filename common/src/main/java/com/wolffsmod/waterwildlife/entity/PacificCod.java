package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pacific cod, Pazifischer Kabeljau, morue du Pacifique. Hunts above the bottom of the cold North Pacific. */
public class PacificCod extends WildFish
{
    public PacificCod(EntityType<? extends PacificCod> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PACIFIC_COD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pacific_cod.";
    }
}
