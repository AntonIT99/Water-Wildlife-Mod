package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Dwarf gourami, Zwergfadenfisch, gourami nain. Feels its way through dense plants. */
public class DwarfGourami extends WildFish
{
    public DwarfGourami(EntityType<? extends DwarfGourami> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.DWARF_GOURAMI;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.dwarf_gourami.";
    }
}
