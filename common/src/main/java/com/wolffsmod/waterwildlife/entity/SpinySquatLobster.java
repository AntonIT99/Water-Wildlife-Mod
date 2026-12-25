package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Spiny squat lobster, Bunter Springkrebs, galathée multicolore. Hangs in crevices by day and snaps away backwards. */
public class SpinySquatLobster extends WildFish
{
    public SpinySquatLobster(EntityType<? extends SpinySquatLobster> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SPINY_SQUAT_LOBSTER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.spiny_squat_lobster.";
    }
}
