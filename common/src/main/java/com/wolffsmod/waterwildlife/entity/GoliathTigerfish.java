package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Goliath tigerfish, Goliath-Tigersalmler, poisson-tigre goliath. The great hunter of the Congo. */
public class GoliathTigerfish extends WildFish
{
    public GoliathTigerfish(EntityType<? extends GoliathTigerfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GOLIATH_TIGERFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.goliath_tigerfish.";
    }
}
