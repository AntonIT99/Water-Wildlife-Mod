package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European lobster, Europäischer Hummer, homard européen. Leaves its hole among the rocks at night. */
public class EuropeanLobster extends WildFish
{
    public EuropeanLobster(EntityType<? extends EuropeanLobster> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_LOBSTER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_lobster.";
    }
}
