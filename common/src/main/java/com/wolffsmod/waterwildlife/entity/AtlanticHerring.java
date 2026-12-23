package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Atlantic herring, Hering, hareng. Large silver shoals, and food for almost everything larger. */
public class AtlanticHerring extends WildFish
{
    public AtlanticHerring(EntityType<? extends AtlanticHerring> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ATLANTIC_HERRING;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.atlantic_herring.";
    }
}
