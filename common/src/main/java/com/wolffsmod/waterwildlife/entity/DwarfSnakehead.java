package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Dwarf snakehead, Zwerg-Schlangenkopf, tête-de-serpent nain. Small night hunter of hill streams. */
public class DwarfSnakehead extends WildFish
{
    public DwarfSnakehead(EntityType<? extends DwarfSnakehead> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.DWARF_SNAKEHEAD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.dwarf_snakehead.";
    }
}
