package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Commerson's Dolphin, Commerson-Delfin, Dauphin de Commerson. */
public class CommersonsDolphin extends WildFish
{
    public CommersonsDolphin(EntityType<? extends CommersonsDolphin> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMERSONS_DOLPHIN;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.commersons_dolphin.";
    }
}
