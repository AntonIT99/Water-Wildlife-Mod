package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Atlantic bonito, Pelamide, bonite à dos rayé. Follows the anchovies into the Black Sea in spring. */
public class AtlanticBonito extends WildFish
{
    public AtlanticBonito(EntityType<? extends AtlanticBonito> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ATLANTIC_BONITO;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.atlantic_bonito.";
    }
}
