package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Longspine snipefish, Schnepfenfisch, bécasse de mer. A pink fish with a tube for a snout and a long spine on its back. */
public class LongspineSnipefish extends WildFish
{
    public LongspineSnipefish(EntityType<? extends LongspineSnipefish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LONGSPINE_SNIPEFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.longspine_snipefish.";
    }
}
